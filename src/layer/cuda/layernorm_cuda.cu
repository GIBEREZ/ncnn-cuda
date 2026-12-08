// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "layernorm_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

// Match float32_to_bfloat16(), including ties away from zero.
struct LayerNormBFloat16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return __uint_as_float((unsigned int)bits << 16);
    }

    __device__ void operator=(float value)
    {
        bits = (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
    }
};

static __device__ __forceinline__ float layernorm_warp_sum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return value;
}

template<int block_size>
static __device__ __forceinline__ float layernorm_block_sum(float value, float* warp_sums)
{
    value = layernorm_warp_sum(value);
    if (block_size == 32)
        return __shfl_sync(0xffffffff, value, 0);

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0)
        warp_sums[warp] = value;
    __syncthreads();

    if (warp == 0)
    {
        value = lane < block_size / 32 ? warp_sums[lane] : 0.f;
        value = layernorm_warp_sum(value);
        if (lane == 0)
            warp_sums[0] = value;
    }
    __syncthreads();

    return warp_sums[0];
}

template<int block_size, typename T>
__global__ __launch_bounds__(block_size) void layernorm_kernel(T* data, size_t cstep,
                                                               int groups_per_channel, int group_size,
                                                               float eps, const float* gamma,
                                                               const float* beta)
{
    __shared__ float reduce_sums[block_size / 32];

    const int group_index = blockIdx.x;
    const int channel = group_index / groups_per_channel;
    const int group_in_channel = group_index - channel * groups_per_channel;
    T* ptr = data + channel * cstep + group_in_channel * group_size;

    const float anchor = ptr[0];
    float sum = 0.f;
    for (int i = threadIdx.x; i < group_size; i += block_size)
        sum += (float)ptr[i] - anchor;
    const float mean = anchor + layernorm_block_sum<block_size>(sum, reduce_sums) / group_size;

    float sqsum = 0.f;
    for (int i = threadIdx.x; i < group_size; i += block_size)
    {
        const float diff = (float)ptr[i] - mean;
        sqsum += diff * diff;
    }
    // All warps must finish reading the first reduction before reusing its scratch.
    __syncthreads();
    const float var = layernorm_block_sum<block_size>(sqsum, reduce_sums) / group_size;

    const float a = 1.f / sqrtf(var + eps);
    const float b = -mean * a;
    if (gamma && beta)
    {
        for (int i = threadIdx.x; i < group_size; i += block_size)
        {
            const float v = __fadd_rn(__fmul_rn(ptr[i], a), b);
            ptr[i] = __fadd_rn(__fmul_rn(v, gamma[i]), beta[i]);
        }
    }
    else
    {
        for (int i = threadIdx.x; i < group_size; i += block_size)
            ptr[i] = __fadd_rn(__fmul_rn(ptr[i], a), b);
    }
}

// Norm statistics and affine use FP32 even when FP16 arithmetic is permitted.
template<typename T>
static void layernorm_dispatch(T* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                               float eps, const float* gamma, const float* beta)
{
    if (group_size <= 32)
        layernorm_kernel<32><<<groups, 32>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else if (group_size <= 128)
        layernorm_kernel<128><<<groups, 128>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else if (group_size <= 1024)
        layernorm_kernel<256><<<groups, 256>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else if (groups >= 128)
        layernorm_kernel<256><<<groups, 256>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else
        layernorm_kernel<1024><<<groups, 1024>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
}

int LayerNorm_cuda::forward_cuda(CudaMat& bottom_top_blob, const Option& opt, const char* path) const
{
    if (bottom_top_blob.elemsize != 4u && (bottom_top_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        return layernorm_cuda_error(path, "unsupported element size or disabled 16-bit storage");
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data))
        return layernorm_cuda_error(path, "missing device affine weights");

    int channels;
    size_t cstep;
    int groups_per_channel;
    int group_size;

    const int dims = bottom_top_blob.dims;
    if (dims == 1)
    {
        channels = 1;
        cstep = bottom_top_blob.w;
        groups_per_channel = 1;
        group_size = bottom_top_blob.w;
    }
    else if (dims == 2)
    {
        channels = 1;
        cstep = bottom_top_blob.w * bottom_top_blob.h;
        group_size = bottom_top_blob.w;
        groups_per_channel = bottom_top_blob.h;
    }
    else if (dims == 3)
    {
        channels = bottom_top_blob.c;
        cstep = bottom_top_blob.cstep;
        if (affine_size == bottom_top_blob.w)
        {
            group_size = bottom_top_blob.w;
            groups_per_channel = bottom_top_blob.h;
        }
        else
        {
            group_size = bottom_top_blob.w * bottom_top_blob.h;
            groups_per_channel = 1;
        }
    }
    else if (dims == 4)
    {
        channels = bottom_top_blob.c;
        cstep = bottom_top_blob.cstep;
        if (affine_size == bottom_top_blob.w)
        {
            group_size = bottom_top_blob.w;
            groups_per_channel = bottom_top_blob.h * bottom_top_blob.d;
        }
        else if (affine_size == bottom_top_blob.w * bottom_top_blob.h)
        {
            group_size = bottom_top_blob.w * bottom_top_blob.h;
            groups_per_channel = bottom_top_blob.d;
        }
        else
        {
            group_size = bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;
            groups_per_channel = 1;
        }
    }
    else
    {
        return layernorm_cuda_error(path, "incompatible normalization parameters or shape");
    }

    if (group_size <= 0 || groups_per_channel <= 0 || channels <= 0 || (affine && affine_size != group_size))
        return layernorm_cuda_error(path, "incompatible normalization parameters or shape");

    const int groups = channels * groups_per_channel;
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    const float* beta = affine ? static_cast<const float*>(beta_data_cuda.gpu_data) : 0;

    if (bottom_top_blob.elemsize == 4u)
        layernorm_dispatch(static_cast<float*>(bottom_top_blob.gpu_data), cstep, groups, group_size, groups_per_channel, eps, gamma, beta);
    else if (opt.use_bf16_storage)
        layernorm_dispatch(static_cast<LayerNormBFloat16*>(bottom_top_blob.gpu_data), cstep, groups, group_size, groups_per_channel, eps, gamma, beta);
    else
        layernorm_dispatch(static_cast<__half*>(bottom_top_blob.gpu_data), cstep, groups, group_size, groups_per_channel, eps, gamma, beta);

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return layernorm_cuda_error(path, cudaGetErrorString(status));
    return 0;
}

} // namespace ncnn
#endif // NCNN_CUDA
