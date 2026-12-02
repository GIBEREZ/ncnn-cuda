// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "groupnorm_cuda.h"

namespace ncnn {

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

int GroupNorm_cuda::forward_cuda(CudaMat& bottom_top_blob) const
{
    if (!bottom_top_blob.gpu_data || bottom_top_blob.empty() || bottom_top_blob.elemsize != sizeof(float))
        return -1;
    if (group <= 0 || channels <= 0 || channels % group != 0)
        return -1;
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data))
        return -1;

    const int actual_channels = bottom_top_blob.dims == 1 ? bottom_top_blob.w : bottom_top_blob.dims == 2 ? bottom_top_blob.h : bottom_top_blob.c;
    if (actual_channels != channels)
        return -1;

    const int size = bottom_top_blob.dims == 1 ? 1 : bottom_top_blob.dims == 2 ? bottom_top_blob.w : bottom_top_blob.w * bottom_top_blob.h * bottom_top_blob.d;
    const size_t cstep = bottom_top_blob.dims == 1 ? 1 : bottom_top_blob.dims == 2 ? bottom_top_blob.w : bottom_top_blob.cstep;
    const int channels_g = channels / group;
    const int group_area = size * channels_g;

    const float* input = static_cast<const float*>(bottom_top_blob.gpu_data);
    float* output = static_cast<float*>(bottom_top_blob.gpu_data);
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    const float* beta = affine ? static_cast<const float*>(beta_data_cuda.gpu_data) : 0;

    if (group_area <= 32)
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

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace ncnn
