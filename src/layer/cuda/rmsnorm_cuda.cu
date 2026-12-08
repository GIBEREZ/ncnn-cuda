// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

// Match float32_to_bfloat16(), including ties away from zero.
struct RMSNormBFloat16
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

static __device__ __forceinline__ float rmsnorm_warp_sum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return value;
}

template<int block_size>
static __device__ __forceinline__ float rmsnorm_block_sum(float value, float* warp_sums)
{
    value = rmsnorm_warp_sum(value);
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
        value = rmsnorm_warp_sum(value);
        if (lane == 0)
            warp_sums[0] = value;
    }
    __syncthreads();

    return warp_sums[0];
}

template<int block_size, typename T>
static __global__ void rmsnorm_kernel(T* data, size_t cstep, int group_size, int groups_per_channel,
                                      float eps, const float* gamma)
{
    __shared__ float warp_sums[block_size / 32];

    const int group = blockIdx.x;
    const size_t group_offset = (size_t)(group / groups_per_channel) * cstep
                                + (size_t)(group % groups_per_channel) * group_size;
    T* ptr = data + group_offset;

    float sum = 0.f;
    for (int i = threadIdx.x; i < group_size; i += block_size)
    {
        const float v = ptr[i];
        sum = fmaf(v, v, sum);
    }

    sum = rmsnorm_block_sum<block_size>(sum, warp_sums);
    const float scale = rsqrtf(sum / group_size + eps);

    if (gamma)
    {
        for (int i = threadIdx.x; i < group_size; i += block_size)
            ptr[i] = __fmul_rn(__fmul_rn(ptr[i], scale), gamma[i]);
    }
    else
    {
        for (int i = threadIdx.x; i < group_size; i += block_size)
            ptr[i] = __fmul_rn(ptr[i], scale);
    }
}

template<int block_size>
static __global__ void rmsnorm_vec4_kernel(float* data, size_t cstep, int group_size, int groups_per_channel,
                                           float eps, const float* gamma)
{
    __shared__ float warp_sums[block_size / 32];

    const int group = blockIdx.x;
    const size_t group_offset = (size_t)(group / groups_per_channel) * cstep
                                + (size_t)(group % groups_per_channel) * group_size;
    float* ptr = data + group_offset;
    const int group_size4 = group_size / 4;

    float sum0 = 0.f;
    float sum1 = 0.f;
    float sum2 = 0.f;
    float sum3 = 0.f;
    const float4* ptr4 = reinterpret_cast<const float4*>(ptr);
    for (int i = threadIdx.x; i < group_size4; i += block_size)
    {
        const float4 v = ptr4[i];
        sum0 = fmaf(v.x, v.x, sum0);
        sum1 = fmaf(v.y, v.y, sum1);
        sum2 = fmaf(v.z, v.z, sum2);
        sum3 = fmaf(v.w, v.w, sum3);
    }

    float sum = (sum0 + sum1) + (sum2 + sum3);
    sum = rmsnorm_block_sum<block_size>(sum, warp_sums);
    const float scale = rsqrtf(sum / group_size + eps);

    float4* out4 = reinterpret_cast<float4*>(ptr);
    if (gamma)
    {
        const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
        for (int i = threadIdx.x; i < group_size4; i += block_size)
        {
            const float4 v = out4[i];
            const float4 g = gamma4[i];
            out4[i] = make_float4(__fmul_rn(__fmul_rn(v.x, scale), g.x),
                                  __fmul_rn(__fmul_rn(v.y, scale), g.y),
                                  __fmul_rn(__fmul_rn(v.z, scale), g.z),
                                  __fmul_rn(__fmul_rn(v.w, scale), g.w));
        }
    }
    else
    {
        for (int i = threadIdx.x; i < group_size4; i += block_size)
        {
            const float4 v = out4[i];
            out4[i] = make_float4(__fmul_rn(v.x, scale), __fmul_rn(v.y, scale),
                                  __fmul_rn(v.z, scale), __fmul_rn(v.w, scale));
        }
    }
}

template<int block_size>
static void rmsnorm_launch(float* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                           float eps, const float* gamma)
{
    if (group_size % 4 == 0)
        rmsnorm_vec4_kernel<block_size><<<groups, block_size>>>(data, cstep, group_size, groups_per_channel, eps, gamma);
    else
        rmsnorm_kernel<block_size><<<groups, block_size>>>(data, cstep, group_size, groups_per_channel, eps, gamma);
}

// FP16 arithmetic is a permission. Statistics and affine stay in FP32 for both settings.
template<int block_size, typename T>
static void rmsnorm_launch(T* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                           float eps, const float* gamma)
{
    rmsnorm_kernel<block_size><<<groups, block_size>>>(data, cstep, group_size, groups_per_channel, eps, gamma);
}

template<typename T>
static void rmsnorm_dispatch(T* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                             float eps, const float* gamma)
{
    if (group_size <= 32)
        rmsnorm_launch<32>(data, cstep, groups, group_size, groups_per_channel, eps, gamma);
    else if (group_size <= 128)
        rmsnorm_launch<128>(data, cstep, groups, group_size, groups_per_channel, eps, gamma);
    else
        rmsnorm_launch<256>(data, cstep, groups, group_size, groups_per_channel, eps, gamma);
}

int RMSNorm_cuda::forward_cuda(CudaMat& bottom_top_blob, const Option& opt, const char* path) const
{
    if (bottom_top_blob.elemsize != 4u && (bottom_top_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        return rmsnorm_cuda_error(path, "unsupported element size or disabled 16-bit storage");
    if (affine && !gamma_data_cuda.gpu_data)
        return rmsnorm_cuda_error(path, "missing device affine weights");

    const int dims = bottom_top_blob.dims;
    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h;
    const int d = bottom_top_blob.d;
    const int channels = bottom_top_blob.c;

    int group_size = 0;
    int groups_per_channel = 0;

    if (dims == 1)
    {
        group_size = w;
        groups_per_channel = 1;
    }
    else if (dims == 2)
    {
        group_size = w;
        groups_per_channel = h;
    }
    else if (dims == 3)
    {
        if (affine_size == w)
        {
            group_size = w;
            groups_per_channel = h;
        }
        else
        {
            group_size = w * h;
            groups_per_channel = 1;
        }
    }
    else if (dims == 4)
    {
        if (affine_size == w)
        {
            group_size = w;
            groups_per_channel = d * h;
        }
        else if (affine_size == w * h)
        {
            group_size = w * h;
            groups_per_channel = d;
        }
        else
        {
            group_size = w * h * d;
            groups_per_channel = 1;
        }
    }
    else
    {
        return rmsnorm_cuda_error(path, "incompatible normalization parameters or shape");
    }

    if (group_size <= 0 || groups_per_channel <= 0 || channels <= 0 || (affine && group_size != affine_size))
        return rmsnorm_cuda_error(path, "incompatible normalization parameters or shape");

    const int groups = channels * groups_per_channel;
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;

    if (bottom_top_blob.elemsize == 4u)
        rmsnorm_dispatch(static_cast<float*>(bottom_top_blob.gpu_data), bottom_top_blob.cstep, groups, group_size, groups_per_channel, eps, gamma);
    else if (opt.use_bf16_storage)
        rmsnorm_dispatch(static_cast<RMSNormBFloat16*>(bottom_top_blob.gpu_data), bottom_top_blob.cstep, groups, group_size, groups_per_channel, eps, gamma);
    else
        rmsnorm_dispatch(static_cast<__half*>(bottom_top_blob.gpu_data), bottom_top_blob.cstep, groups, group_size, groups_per_channel, eps, gamma);

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return rmsnorm_cuda_error(path, cudaGetErrorString(status));
    return 0;
}

} // namespace ncnn
#endif // NCNN_CUDA
