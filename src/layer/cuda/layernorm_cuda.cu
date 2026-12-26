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

    // Every warp finishes the same reduction tree. Separate scratch for the
    // two passes lets each warp use the result without a second barrier.
    const int warps = block_size / 32;
    value = warp_sums[lane % warps];
    for (int offset = warps / 2; offset > 0; offset /= 2)
        value += __shfl_xor_sync(0xffffffff, value, offset);
    return value;
}

template<int block_size, int cached = 0, typename T>
__global__ __launch_bounds__(block_size) void layernorm_kernel(T* data, size_t cstep,
                                                               int groups_per_channel, int group_size,
                                                               float eps, const float* gamma,
                                                               const float* beta)
{
    __shared__ float reduce_sums[2][block_size / 32];

    const int group_index = blockIdx.x;
    const int channel = group_index / groups_per_channel;
    const int group_in_channel = group_index - channel * groups_per_channel;
    T* ptr = data + channel * cstep + group_in_channel * group_size;

    // Cache complete strips in registers. Keep the original column assignment
    // and FP32 summation order, including on unaligned views.
    const int tid = threadIdx.x;
    const int span = cached ? cached * block_size : group_size - tid;
    float values[cached ? cached : 1];
    const float anchor = ptr[0];
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < span; i += block_size)
    {
        const float v = ptr[tid + i];
        if (cached)
            values[i / block_size] = v;
        sum += v - anchor;
    }
    const float mean = anchor + layernorm_block_sum<block_size>(sum, reduce_sums[0]) / group_size;

    float sqsum = 0.f;
    #pragma unroll
    for (int i = 0; i < span; i += block_size)
    {
        const float v = cached ? values[i / block_size] : (float)ptr[tid + i];
        const float diff = v - mean;
        sqsum += diff * diff;
    }
    const float var = layernorm_block_sum<block_size>(sqsum, reduce_sums[1]) / group_size;

    const float a = 1.f / sqrtf(var + eps);
    const float b = -mean * a;
    #pragma unroll
    for (int i = 0; i < span; i += block_size)
    {
        const float x = cached ? values[i / block_size] : (float)ptr[tid + i];
        float v = __fadd_rn(__fmul_rn(x, a), b);
        if (gamma && beta)
            v = __fadd_rn(__fmul_rn(v, gamma[tid + i]), beta[tid + i]);
        ptr[tid + i] = v;
    }
}

template<int block_size, typename T>
static void layernorm_launch(T* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                             float eps, const float* gamma, const float* beta, cudaStream_t stream)
{
    if (group_size == block_size * 4)
        layernorm_kernel<block_size, 4><<<groups, block_size, 0, stream>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else if (group_size == block_size * 8)
        layernorm_kernel<block_size, 8><<<groups, block_size, 0, stream>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else if (group_size == block_size * 16)
        layernorm_kernel<block_size, 16><<<groups, block_size, 0, stream>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else
        layernorm_kernel<block_size><<<groups, block_size, 0, stream>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
}

// Norm statistics and affine use FP32 even when FP16 arithmetic is permitted.
template<typename T>
static void layernorm_dispatch(T* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                               float eps, const float* gamma, const float* beta, cudaStream_t stream)
{
    if (group_size <= 32)
        layernorm_kernel<32><<<groups, 32, 0, stream>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else if (group_size <= 128)
        layernorm_kernel<128><<<groups, 128, 0, stream>>>(data, cstep, groups_per_channel, group_size, eps, gamma, beta);
    else if (group_size <= 1024 || groups >= 128)
        layernorm_launch<256>(data, cstep, groups, group_size, groups_per_channel, eps, gamma, beta, stream);
    else
        layernorm_launch<1024>(data, cstep, groups, group_size, groups_per_channel, eps, gamma, beta, stream);
}

int LayerNorm_cuda::layernorm_cuda(const CudaMat& source, CudaMat& input_blob, const char* path, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA LayerNorm %s failed  get_stream returned %d", path, stream_ret);
        return stream_ret;
    }

    if (&source != &input_blob)
    {
        const size_t channel_bytes = (size_t)source.w * source.h * source.d * source.elemsize;
        const cudaError_t copy_err = cudaMemcpy2DAsync(input_blob.gpu_data, input_blob.cstep * input_blob.elemsize,
                                                       source.gpu_data, source.cstep * source.elemsize,
                                                       channel_bytes, source.c, cudaMemcpyDeviceToDevice, stream);
        if (copy_err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA LayerNorm forward failed  input copy failed  %s", cudaGetErrorString(copy_err));
            return -1;
        }
    }

    if (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        return layernorm_cuda_error(path, "unsupported element size or disabled 16-bit storage");
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data))
        return layernorm_cuda_error(path, "missing device affine weights");

    int channels;
    size_t cstep;
    int groups_per_channel;
    int group_size;

    const int dims = input_blob.dims;
    if (dims == 1)
    {
        channels = 1;
        cstep = input_blob.w;
        groups_per_channel = 1;
        group_size = input_blob.w;
    }
    else if (dims == 2)
    {
        channels = 1;
        cstep = input_blob.w * input_blob.h;
        group_size = input_blob.w;
        groups_per_channel = input_blob.h;
    }
    else if (dims == 3)
    {
        channels = input_blob.c;
        cstep = input_blob.cstep;
        if (affine_size == input_blob.w)
        {
            group_size = input_blob.w;
            groups_per_channel = input_blob.h;
        }
        else
        {
            group_size = input_blob.w * input_blob.h;
            groups_per_channel = 1;
        }
    }
    else if (dims == 4)
    {
        channels = input_blob.c;
        cstep = input_blob.cstep;
        if (affine_size == input_blob.w)
        {
            group_size = input_blob.w;
            groups_per_channel = input_blob.h * input_blob.d;
        }
        else if (affine_size == input_blob.w * input_blob.h)
        {
            group_size = input_blob.w * input_blob.h;
            groups_per_channel = input_blob.d;
        }
        else
        {
            group_size = input_blob.w * input_blob.h * input_blob.d;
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

    if (input_blob.elemsize == 4u)
        layernorm_dispatch(static_cast<float*>(input_blob.gpu_data), cstep, groups, group_size, groups_per_channel, eps, gamma, beta, stream);
    else if (opt.use_bf16_storage)
        layernorm_dispatch(static_cast<LayerNormBFloat16*>(input_blob.gpu_data), cstep, groups, group_size, groups_per_channel, eps, gamma, beta, stream);
    else
        layernorm_dispatch(static_cast<__half*>(input_blob.gpu_data), cstep, groups, group_size, groups_per_channel, eps, gamma, beta, stream);

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return layernorm_cuda_error(path, cudaGetErrorString(status));
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
