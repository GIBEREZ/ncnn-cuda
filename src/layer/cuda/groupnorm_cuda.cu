// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "groupnorm_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

// Match float32_to_bfloat16(), including ties away from zero.
struct GroupNormBFloat16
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

template<typename T>
static __device__ T groupnorm_warp_sum(T value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return value;
}

template<int block_size, typename T>
static __device__ T groupnorm_block_sum(T value, T* warp_sums)
{
    value = groupnorm_warp_sum(value);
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
        value = groupnorm_warp_sum(value);
        if (lane == 0)
            warp_sums[0] = value;
    }
    __syncthreads();

    return warp_sums[0];
}

template<int block_size>
__global__ void groupnorm_kernel(const float* input, float* output, size_t cstep, int size, int channels_g, float eps,
                                 const float* gamma, const float* beta)
{
    __shared__ double reduce_sums[block_size / 32];

    const int group = blockIdx.x;
    const int channel_begin = group * channels_g;
    const int tid = threadIdx.x;
    const int group_area = size * channels_g;
    const float* group_input = input + channel_begin * cstep;
    float* group_output = output + channel_begin * cstep;

    float anchor = group_input[0];
    double sum = 0.0;
    for (int q = 0; q < channels_g; q++)
    {
        const float* ptr = group_input + q * cstep;
        for (int i = tid; i < size; i += block_size)
            sum += ptr[i] - anchor;
    }
    const double mean = anchor + groupnorm_block_sum<block_size>(sum, reduce_sums) / group_area;

    double sqsum = 0.0;
    for (int q = 0; q < channels_g; q++)
    {
        const float* ptr = group_input + q * cstep;
        for (int i = tid; i < size; i += block_size)
        {
            const double diff = ptr[i] - mean;
            sqsum += diff * diff;
        }
    }
    const double var = groupnorm_block_sum<block_size>(sqsum, reduce_sums) / group_area;
    const double inv_stddev = 1.0 / sqrt(var + eps);

    for (int q = 0; q < channels_g; q++)
    {
        const float* ptr = group_input + q * cstep;
        float* outptr = group_output + q * cstep;
        const int channel = channel_begin + q;
        const float pa = gamma ? (float)(inv_stddev * gamma[channel]) : (float)inv_stddev;
        const float pb = gamma ? (float)(-mean * inv_stddev * gamma[channel] + beta[channel]) : (float)(-mean * inv_stddev);
        for (int i = tid; i < size; i += block_size)
            outptr[i] = ptr[i] * pa + pb;
    }
}

__global__ void groupnorm_small_kernel(const float* input, float* output, size_t cstep, int size, int channels_g,
                                       int groups, float eps, const float* gamma, const float* beta)
{
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups)
        return;

    const int channel_begin = group * channels_g;
    const int group_area = size * channels_g;
    const float* group_input = input + channel_begin * cstep;
    float* group_output = output + channel_begin * cstep;
    const float anchor = group_input[0];

    double sum = 0.0;
    for (int t = 0; t < group_area; t++)
    {
        const int q = t / size;
        const int i = t - q * size;
        sum += group_input[q * cstep + i] - anchor;
    }
    const double mean = anchor + sum / group_area;

    double sqsum = 0.0;
    for (int t = 0; t < group_area; t++)
    {
        const int q = t / size;
        const int i = t - q * size;
        const double diff = group_input[q * cstep + i] - mean;
        sqsum += diff * diff;
    }

    const double inv_stddev = 1.0 / sqrt(sqsum / group_area + eps);
    for (int t = 0; t < group_area; t++)
    {
        const int q = t / size;
        const int i = t - q * size;
        const int channel = channel_begin + q;
        const float pa = gamma ? (float)(inv_stddev * gamma[channel]) : (float)inv_stddev;
        const float pb = gamma ? (float)(-mean * inv_stddev * gamma[channel] + beta[channel]) : (float)(-mean * inv_stddev);
        group_output[q * cstep + i] = group_input[q * cstep + i] * pa + pb;
    }
}

// Each block normalizes one group. Offset calculations skip channel padding.
template<typename T>
static __global__ void groupnorm_16bit_kernel(T* data, size_t cstep, int size, int channels_g,
                                               float eps, const float* gamma, const float* beta)
{
    __shared__ float warp_sums[8];
    const int first_channel = blockIdx.x * channels_g;
    T* group_data = data + first_channel * cstep;
    const int count = size * channels_g;
    const float anchor = group_data[0];
    float sum = 0.f;
    for (int t = threadIdx.x; t < count; t += 256)
        sum += (float)group_data[(t / size) * cstep + t % size] - anchor;
    const float mean = anchor + groupnorm_block_sum<256>(sum, warp_sums) / count;

    float sqsum = 0.f;
    for (int t = threadIdx.x; t < count; t += 256)
    {
        const float x = (float)group_data[(t / size) * cstep + t % size] - mean;
        sqsum += x * x;
    }
    __syncthreads();
    const float variance = groupnorm_block_sum<256>(sqsum, warp_sums) / count;
    const float scale = 1.f / sqrtf(variance + eps);
    for (int t = threadIdx.x; t < count; t += 256)
    {
        const int q = t / size;
        T& value = group_data[q * cstep + t % size];
        float result = ((float)value - mean) * scale;
        if (gamma)
            result = __fadd_rn(__fmul_rn(result, gamma[first_channel + q]), beta[first_channel + q]);
        value = result;
    }
}

int GroupNorm_cuda::forward_cuda(CudaMat& bottom_top_blob, const Option& opt, const char* path) const
{
    if (bottom_top_blob.elemsize != 4u && (bottom_top_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        return groupnorm_cuda_error(path, "unsupported element size or disabled 16-bit storage");
    if (group <= 0 || channels <= 0 || channels % group != 0)
        return groupnorm_cuda_error(path, "incompatible normalization parameters or shape");
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data))
        return groupnorm_cuda_error(path, "missing device affine weights");

    const int actual_channels = bottom_top_blob.dims == 1 ? bottom_top_blob.w : bottom_top_blob.dims == 2 ? bottom_top_blob.h : bottom_top_blob.c;
    if (actual_channels != channels)
        return groupnorm_cuda_error(path, "incompatible normalization parameters or shape");

    const int size = bottom_top_blob.dims == 1 ? 1 : bottom_top_blob.dims == 2 ? bottom_top_blob.w : bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;
    const size_t cstep = bottom_top_blob.dims == 1 ? 1 : bottom_top_blob.dims == 2 ? bottom_top_blob.w : bottom_top_blob.cstep;
    const int channels_g = channels / group;
    const int group_area = size * channels_g;

    const float* input = static_cast<const float*>(bottom_top_blob.gpu_data);
    float* output = static_cast<float*>(bottom_top_blob.gpu_data);
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    const float* beta = affine ? static_cast<const float*>(beta_data_cuda.gpu_data) : 0;

    // Both arithmetic settings retain FP32 mean, variance, and affine for 16-bit storage.
    if (bottom_top_blob.elemsize == 2u)
    {
        if (opt.use_bf16_storage)
            groupnorm_16bit_kernel<<<group, 256>>>(static_cast<GroupNormBFloat16*>(bottom_top_blob.gpu_data), cstep, size, channels_g, eps, gamma, beta);
        else
            groupnorm_16bit_kernel<<<group, 256>>>(static_cast<__half*>(bottom_top_blob.gpu_data), cstep, size, channels_g, eps, gamma, beta);
    }
    else if (group_area <= 32)
    {
        const int threads = 256;
        const int blocks = (group + threads - 1) / threads;
        groupnorm_small_kernel<<<blocks, threads>>>(input, output, cstep, size, channels_g, group, eps, gamma, beta);
    }
    else if (group_area <= 128)
    {
        groupnorm_kernel<32><<<group, 32>>>(input, output, cstep, size, channels_g, eps, gamma, beta);
    }
    else if (group_area <= 1024)
    {
        groupnorm_kernel<128><<<group, 128>>>(input, output, cstep, size, channels_g, eps, gamma, beta);
    }
    else
    {
        groupnorm_kernel<256><<<group, 256>>>(input, output, cstep, size, channels_g, eps, gamma, beta);
    }

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return groupnorm_cuda_error(path, cudaGetErrorString(status));
    return 0;
}

} // namespace ncnn
#endif // NCNN_CUDA
