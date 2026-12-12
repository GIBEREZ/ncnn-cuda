// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "normalize_cuda.h"

#if NCNN_CUDA

#include <cooperative_groups.h>

namespace ncnn {

namespace cg = cooperative_groups;

static __device__ __forceinline__ float normalize_eps_coeff(float sqsum, float eps, int eps_mode)
{
    if (eps_mode == 0)
        return 1.f / sqrtf(sqsum + eps);

    if (eps_mode == 1)
        return 1.f / fmaxf(sqrtf(sqsum), eps);

    return 1.f / sqrtf(fmaxf(sqsum, eps));
}

static __device__ __forceinline__ float normalize_warp_sum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return value;
}

template<int block_size>
static __device__ __forceinline__ float normalize_block_sum(float value, float* warp_sums)
{
    value = normalize_warp_sum(value);

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0)
        warp_sums[warp] = value;
    __syncthreads();

    if (warp == 0)
    {
        value = lane < block_size / 32 ? warp_sums[lane] : 0.f;
        value = normalize_warp_sum(value);
        if (lane == 0)
            warp_sums[0] = value;
    }
    __syncthreads();

    return warp_sums[0];
}

template<int block_size>
__global__ void normalize_spatial_channel_kernel(const float* input, float* output, const float* scale,
                                                size_t cstep, int size, float eps, int eps_mode,
                                                int channel_shared)
{
    __shared__ float warp_sums[block_size / 32];

    const int q = blockIdx.x;
    const float* ptr = input + q * cstep;
    float* outptr = output + q * cstep;

    float sqsum = 0.f;
    for (int i = threadIdx.x; i < size; i += block_size)
    {
        const float v = ptr[i];
        sqsum = fmaf(v, v, sqsum);
    }

    sqsum = normalize_block_sum<block_size>(sqsum, warp_sums);
    const float a = normalize_eps_coeff(sqsum, eps, eps_mode);
    const float factor = a * scale[channel_shared ? 0 : q];

    for (int i = threadIdx.x; i < size; i += block_size)
        outptr[i] = ptr[i] * factor;
}

template<int block_size>
__global__ void normalize_channel_atomic_sum_kernel(const float* input, float* coeff,
                                                    size_t cstep, int size)
{
    __shared__ float warp_sums[block_size / 32];

    const int q = blockIdx.x;
    const float* ptr = input + q * cstep;

    float sqsum = 0.f;
    for (int i = threadIdx.x; i < size; i += block_size)
    {
        const float v = ptr[i];
        sqsum = fmaf(v, v, sqsum);
    }

    sqsum = normalize_block_sum<block_size>(sqsum, warp_sums);
    if (threadIdx.x == 0)
        atomicAdd(coeff, sqsum);
}

__global__ void normalize_global_apply_kernel(const float* input, float* output, const float* scale,
                                              const float* sqsum, size_t cstep, int size, float eps,
                                              int eps_mode, int channel_shared)
{
    __shared__ float a;

    if (threadIdx.x == 0)
        a = normalize_eps_coeff(sqsum[0], eps, eps_mode);
    __syncthreads();

    const int q = blockIdx.y;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    const size_t channel_offset = q * cstep;
    const float factor = a * scale[channel_shared ? 0 : q];

    if (i + 3 < size)
    {
        const float4 v = *reinterpret_cast<const float4*>(input + channel_offset + i);
        *reinterpret_cast<float4*>(output + channel_offset + i) = make_float4(
            v.x * factor, v.y * factor, v.z * factor, v.w * factor);
    }
    else
    {
        for (int j = i; j < size; j++)
            output[channel_offset + j] = input[channel_offset + j] * factor;
    }
}

template<int block_size>
__global__ void normalize_global_cooperative_kernel(float* data, const float* scale, float* sqsum,
                                                    size_t cstep, int channels, int size, float eps,
                                                    int eps_mode, int channel_shared)
{
    __shared__ float warp_sums[block_size / 32];
    __shared__ float a;

    cg::grid_group grid = cg::this_grid();

    if (blockIdx.x == 0 && threadIdx.x == 0)
        sqsum[0] = 0.f;
    grid.sync();

    for (int q = blockIdx.x; q < channels; q += gridDim.x)
    {
        const float* ptr = data + q * cstep;

        float channel_sqsum = 0.f;
        for (int i = threadIdx.x; i < size; i += block_size)
        {
            const float v = ptr[i];
            channel_sqsum = fmaf(v, v, channel_sqsum);
        }

        channel_sqsum = normalize_block_sum<block_size>(channel_sqsum, warp_sums);
        if (threadIdx.x == 0)
            atomicAdd(sqsum, channel_sqsum);
    }
    grid.sync();

    if (threadIdx.x == 0)
        a = normalize_eps_coeff(sqsum[0], eps, eps_mode);
    __syncthreads();

    const int tiles = (size + block_size * 4 - 1) / (block_size * 4);
    for (int tile_index = blockIdx.x; tile_index < channels * tiles; tile_index += gridDim.x)
    {
        const int q = tile_index / tiles;
        const int tile = tile_index - q * tiles;
        const int i = (tile * block_size + threadIdx.x) * 4;
        const size_t channel_offset = q * cstep;
        const float factor = a * scale[channel_shared ? 0 : q];

        if (i + 3 < size)
        {
            const float4 v = *reinterpret_cast<const float4*>(data + channel_offset + i);
            *reinterpret_cast<float4*>(data + channel_offset + i) = make_float4(
                v.x * factor, v.y * factor, v.z * factor, v.w * factor);
        }
        else
        {
            for (int j = i; j < size; j++)
                data[channel_offset + j] *= factor;
        }
    }
}

__global__ void normalize_channel_per_spatial_kernel(const float* input, float* output, const float* scale,
                                                     size_t cstep, int channels, int size, float eps,
                                                     int eps_mode, int channel_shared)
{
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= size)
        return;

    if (i + 3 >= size)
    {
        for (int j = i; j < size; j++)
        {
            float sqsum = 0.f;
            for (int q = 0; q < channels; q++)
            {
                const float v = input[q * cstep + j];
                sqsum = fmaf(v, v, sqsum);
            }

            const float a = normalize_eps_coeff(sqsum, eps, eps_mode);
            if (channel_shared)
            {
                const float factor = a * scale[0];
                for (int q = 0; q < channels; q++)
                {
                    const size_t offset = q * cstep + j;
                    output[offset] = input[offset] * factor;
                }
            }
            else
            {
                for (int q = 0; q < channels; q++)
                {
                    const size_t offset = q * cstep + j;
                    output[offset] = input[offset] * a * scale[q];
                }
            }
        }
        return;
    }

    float sqsum_x = 0.f;
    float sqsum_y = 0.f;
    float sqsum_z = 0.f;
    float sqsum_w = 0.f;
    for (int q = 0; q < channels; q++)
    {
        const float4 v = *reinterpret_cast<const float4*>(input + q * cstep + i);
        sqsum_x = fmaf(v.x, v.x, sqsum_x);
        sqsum_y = fmaf(v.y, v.y, sqsum_y);
        sqsum_z = fmaf(v.z, v.z, sqsum_z);
        sqsum_w = fmaf(v.w, v.w, sqsum_w);
    }

    const float a_x = normalize_eps_coeff(sqsum_x, eps, eps_mode);
    const float a_y = normalize_eps_coeff(sqsum_y, eps, eps_mode);
    const float a_z = normalize_eps_coeff(sqsum_z, eps, eps_mode);
    const float a_w = normalize_eps_coeff(sqsum_w, eps, eps_mode);

    if (channel_shared)
    {
        const float factor_x = a_x * scale[0];
        const float factor_y = a_y * scale[0];
        const float factor_z = a_z * scale[0];
        const float factor_w = a_w * scale[0];
        for (int q = 0; q < channels; q++)
        {
            const size_t offset = q * cstep + i;
            const float4 v = *reinterpret_cast<const float4*>(input + offset);
            *reinterpret_cast<float4*>(output + offset) = make_float4(
                v.x * factor_x, v.y * factor_y, v.z * factor_z, v.w * factor_w);
        }
    }
    else
    {
        for (int q = 0; q < channels; q++)
        {
            const size_t offset = q * cstep + i;
            const float4 v = *reinterpret_cast<const float4*>(input + offset);
            *reinterpret_cast<float4*>(output + offset) = make_float4(
                v.x * a_x * scale[q], v.y * a_y * scale[q], v.z * a_z * scale[q], v.w * a_w * scale[q]);
        }
    }
}

int Normalize_cuda::normalize_cuda_inplace(CudaMat& input_blob) const
{
    if (input_blob.empty() || !input_blob.gpu_data || input_blob.elemsize != sizeof(float))
        return -1;

    if (!across_spatial && !across_channel)
        return 0;

    if (!scale_data_cuda.gpu_data || scale_data_size < (channel_shared ? 1 : input_blob.c))
        return -1;

    const int size = input_blob.w * input_blob.h * input_blob.d;
    const int channels = input_blob.c;
    const size_t cstep = input_blob.cstep;
    const float* input = static_cast<const float*>(input_blob.gpu_data);
    float* output = static_cast<float*>(input_blob.gpu_data);
    const float* scale = static_cast<const float*>(scale_data_cuda.gpu_data);

    if (across_spatial && !across_channel)
    {
        const int block_size = 256;
        normalize_spatial_channel_kernel<block_size><<<channels, block_size>>>(
            input, output, scale, cstep, size, eps, eps_mode, channel_shared);
    }
    else if (!across_spatial && across_channel)
    {
        const int block_size = 256;
        const int grid_size = (size + block_size * 4 - 1) / (block_size * 4);
        normalize_channel_per_spatial_kernel<<<grid_size, block_size>>>(
            input, output, scale, cstep, channels, size, eps, eps_mode, channel_shared);
    }
    else
    {
        const int block_size = 256;
        if (coeff_cuda.empty())
        {
            coeff_cuda.create(1);
            if (coeff_cuda.empty())
                return -100;
        }

        float* coeff = static_cast<float*>(coeff_cuda.gpu_data);
        const int tiles = (size + block_size * 4 - 1) / (block_size * 4);
        const int blocks = channels * tiles;

        static int max_cooperative_blocks = -1;
        if (max_cooperative_blocks < 0)
        {
            int device = 0;
            int multiprocessor_count = 0;
            int cooperative_launch = 0;
            int active_blocks_per_multiprocessor = 0;
            if (cudaGetDevice(&device) == cudaSuccess
                && cudaDeviceGetAttribute(&multiprocessor_count, cudaDevAttrMultiProcessorCount, device) == cudaSuccess
                && cudaDeviceGetAttribute(&cooperative_launch, cudaDevAttrCooperativeLaunch, device) == cudaSuccess
                && cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks_per_multiprocessor,
                                                                 normalize_global_cooperative_kernel<block_size>,
                                                                 block_size, 0) == cudaSuccess)
                max_cooperative_blocks = cooperative_launch ? multiprocessor_count * active_blocks_per_multiprocessor : 0;
            else
                max_cooperative_blocks = 0;
        }

        int cooperative_blocks = blocks < max_cooperative_blocks ? blocks : max_cooperative_blocks;
        if (cooperative_blocks > 64)
            cooperative_blocks = 64;
        if (cooperative_blocks > 0)
        {
            float* data = output;
            const float* scale_ptr = scale;
            float* sqsum_ptr = coeff;
            size_t cstep_arg = cstep;
            int channels_arg = channels;
            int size_arg = size;
            float eps_arg = eps;
            int eps_mode_arg = eps_mode;
            int channel_shared_arg = channel_shared;
            void* args[] = {
                static_cast<void*>(&data),
                static_cast<void*>(&scale_ptr),
                static_cast<void*>(&sqsum_ptr),
                static_cast<void*>(&cstep_arg),
                static_cast<void*>(&channels_arg),
                static_cast<void*>(&size_arg),
                static_cast<void*>(&eps_arg),
                static_cast<void*>(&eps_mode_arg),
                static_cast<void*>(&channel_shared_arg)
            };
            const cudaError_t error = cudaLaunchCooperativeKernel(
                reinterpret_cast<void*>(normalize_global_cooperative_kernel<block_size>),
                dim3(cooperative_blocks), dim3(block_size), args, 0, 0);
            if (error != cudaSuccess)
                return -1;
        }
        else
        {
            if (cudaMemsetAsync(coeff, 0, sizeof(float)) != cudaSuccess)
                return -1;

            normalize_channel_atomic_sum_kernel<block_size><<<channels, block_size>>>(
                input, coeff, cstep, size);

            const dim3 grid(tiles, channels);
            normalize_global_apply_kernel<<<grid, block_size>>>(
                input, output, scale, coeff, cstep, size, eps, eps_mode, channel_shared);
        }
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Normalize %s failed  kernel launch failed  %s", "inplace", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
