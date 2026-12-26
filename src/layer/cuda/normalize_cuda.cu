// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "normalize_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cooperative_groups.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct NormalizeStorage16
{
    unsigned short bits;

    static __device__ float decode(unsigned short bits)
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    static __device__ unsigned short encode(float value)
    {
        return bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
    }

    __device__ operator float() const { return decode(bits); }
    __device__ void operator=(float value) { bits = encode(value); }
};

namespace cg = cooperative_groups;

// Vectorized accesses are limited to complete groups of four.
static __device__ __forceinline__ float4 normalize_load4(const float* ptr)
{
    return *reinterpret_cast<const float4*>(ptr);
}

static __device__ __forceinline__ void normalize_store4(float* ptr, const float4& v)
{
    *reinterpret_cast<float4*>(ptr) = v;
}

template<bool bf16>
static __device__ __forceinline__ float4 normalize_load4(const NormalizeStorage16<bf16>* ptr)
{
    using Storage = NormalizeStorage16<bf16>;
    const ushort4 v = *reinterpret_cast<const ushort4*>(ptr);
    return make_float4(Storage::decode(v.x), Storage::decode(v.y), Storage::decode(v.z), Storage::decode(v.w));
}

template<bool bf16>
static __device__ __forceinline__ void normalize_store4(NormalizeStorage16<bf16>* ptr, const float4& v)
{
    using Storage = NormalizeStorage16<bf16>;
    *reinterpret_cast<ushort4*>(ptr) = make_ushort4(Storage::encode(v.x), Storage::encode(v.y),
                                                   Storage::encode(v.z), Storage::encode(v.w));
}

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
    if constexpr (block_size == 32)
        return __shfl_sync(0xffffffff, value, 0);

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

template<int block_size, class T>
__global__ void normalize_spatial_channel_kernel(const T* input, T* output, const float* scale,
                                                size_t cstep, int size, float eps, int eps_mode,
                                                int channel_shared)
{
    __shared__ float warp_sums[block_size / 32];

    const int q = blockIdx.x;
    const T* ptr = input + q * cstep;
    T* outptr = output + q * cstep;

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

// A short channel fits in the registers of one block. Preserve FP32
// values across the reduction so the input is loaded and decoded once.
template<int vectors, class T>
static __global__ void normalize_spatial_cached_kernel(T* data, const float* scale, size_t cstep, int size,
                                                       float eps, int eps_mode, int channel_shared)
{
    constexpr int threads_per_block = 256;
    __shared__ float warp_sums[threads_per_block / 32];
    const int q = blockIdx.x;
    T* ptr = data + q * cstep;
    float4 values[vectors];
    float sqsum = 0.f;
    #pragma unroll
    for (int k = 0; k < vectors; ++k)
    {
        const int i = (threadIdx.x + k * threads_per_block) * 4;
        if (i < size)
        {
            const float4 v = normalize_load4(ptr + i);
            values[k] = v;
            sqsum = fmaf(v.x, v.x, sqsum);
            sqsum = fmaf(v.y, v.y, sqsum);
            sqsum = fmaf(v.z, v.z, sqsum);
            sqsum = fmaf(v.w, v.w, sqsum);
        }
    }

    sqsum = normalize_block_sum<threads_per_block>(sqsum, warp_sums);
    const float factor = normalize_eps_coeff(sqsum, eps, eps_mode) * scale[channel_shared ? 0 : q];
    #pragma unroll
    for (int k = 0; k < vectors; ++k)
    {
        const int i = (threadIdx.x + k * threads_per_block) * 4;
        if (i < size)
        {
            const float4 v = values[k];
            normalize_store4(ptr + i, make_float4(v.x * factor, v.y * factor, v.z * factor, v.w * factor));
        }
    }
}

// Map adjacent lanes to adjacent spatial positions. The other lanes
// split the channel reduction. For long reductions stream the data twice.
template<int columns, int items, class T>
static __global__ void normalize_channel_tile_kernel(T* data, const float* scale, size_t cstep,
                                                    int channels, int size, float eps, int eps_mode, int channel_shared)
{
    constexpr int threads_per_block = 128;
    constexpr int rows = threads_per_block / columns;
    const int x = threadIdx.x % columns;
    const int i = blockIdx.x * columns + x;
    const int first = threadIdx.x / columns;

    float values[items ? items : 1];
    float sqsum = 0.f;
    if constexpr (items > 0)
    {
        #pragma unroll
        for (int k = 0; k < items; ++k)
        {
            const int q = first + k * rows;
            if (i < size && q < channels)
            {
                const float v = data[q * cstep + i];
                values[k] = v;
                sqsum = fmaf(v, v, sqsum);
            }
        }
    }
    else if (i < size)
    {
        for (int q = first; q < channels; q += rows)
        {
            const float v = data[q * cstep + i];
            sqsum = fmaf(v, v, sqsum);
        }
    }

    if constexpr (rows > 1)
    {
        __shared__ float partials[4][columns];
        #pragma unroll
        for (int offset = 16; offset >= columns; offset /= 2)
            sqsum += __shfl_down_sync(0xffffffff, sqsum, offset);

        if (threadIdx.x % 32 < columns)
            partials[threadIdx.x / 32][x] = sqsum;
        __syncthreads();
        sqsum = (partials[0][x] + partials[1][x]) + (partials[2][x] + partials[3][x]);
    }

    if (i >= size)
        return;

    const float a = normalize_eps_coeff(sqsum, eps, eps_mode);
    const float factor = channel_shared ? a * scale[0] : a;
    if constexpr (items > 0)
    {
        #pragma unroll
        for (int k = 0; k < items; ++k)
        {
            const int q = first + k * rows;
            if (q < channels)
            {
                const float v = values[k] * factor;
                data[q * cstep + i] = channel_shared ? v : v * scale[q];
            }
        }
    }
    else
    {
        for (int q = first; q < channels; q += rows)
        {
            const size_t index = q * cstep + i;
            const float v = data[index] * factor;
            data[index] = channel_shared ? v : v * scale[q];
        }
    }
}

// Partition the logical tensor instead of launching one reduction per
// channel. One FP32 sum per block is sufficient even for very small planes.
// The cooperative path needs just one grid barrier and no atomic updates.
enum class NormalizePhase { Single, Cooperative, Sum, Apply };

template<NormalizePhase phase, class T>
static __global__ void normalize_global_kernel(T* data, const float* scale, float* partials, size_t cstep,
                                               int channels, int size, float eps, int eps_mode,
                                               int channel_shared, bool vectorized)
{
    constexpr int threads_per_block = 256;
    __shared__ float warp_sums[threads_per_block / 32];
    const int width = vectorized ? size / 4 : size;
    const size_t count = (size_t)width * channels;
    const size_t first = blockIdx.x * threads_per_block + threadIdx.x;
    const size_t stride = gridDim.x * threads_per_block;
    const size_t padding = cstep - size;
    float sqsum = 0.f;

    if constexpr (phase != NormalizePhase::Apply)
    {
        for (size_t j = first; j < count; j += stride)
        {
            const size_t gap = padding ? j / width * padding : 0;
            if (vectorized)
            {
                const float4 v = normalize_load4(data + j * 4 + gap);
                sqsum = fmaf(v.x, v.x, sqsum);
                sqsum = fmaf(v.y, v.y, sqsum);
                sqsum = fmaf(v.z, v.z, sqsum);
                sqsum = fmaf(v.w, v.w, sqsum);
            }
            else
            {
                const float v = data[j + gap];
                sqsum = fmaf(v, v, sqsum);
            }
        }
        sqsum = normalize_block_sum<threads_per_block>(sqsum, warp_sums);
        if constexpr (phase != NormalizePhase::Single)
        {
            if (threadIdx.x == 0)
                partials[blockIdx.x] = sqsum;
        }
        if constexpr (phase == NormalizePhase::Cooperative)
        {
            cg::grid_group grid = cg::this_grid();
            grid.sync();
        }
    }

    if constexpr (phase != NormalizePhase::Sum)
    {
        if constexpr (phase != NormalizePhase::Single)
        {
            const float partial = threadIdx.x < gridDim.x ? partials[threadIdx.x] : 0.f;
            sqsum = normalize_block_sum<threads_per_block>(partial, warp_sums);
        }
        const float a = normalize_eps_coeff(sqsum, eps, eps_mode);
        for (size_t j = first; j < count; j += stride)
        {
            const size_t q = !padding && channel_shared ? 0 : j / width;
            const size_t gap = q * padding;
            const float factor = a * scale[channel_shared ? 0 : q];
            if (vectorized)
            {
                T* ptr = data + j * 4 + gap;
                const float4 v = normalize_load4(ptr);
                normalize_store4(ptr, make_float4(v.x * factor, v.y * factor, v.z * factor, v.w * factor));
            }
            else
            {
                data[j + gap] = data[j + gap] * factor;
            }
        }
    }
}

int Normalize_cuda::normalize_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
{
    if (input_blob.empty() || !input_blob.gpu_data || input_blob.cstep < (size_t)input_blob.w * input_blob.h * input_blob.d)
    {
        NCNN_LOGE("  *  CUDA Normalize inplace failed  invalid input layout");
        return -1;
    }
    if (input_blob.elemsize != sizeof(float) && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
    {
        NCNN_LOGE("  *  CUDA Normalize inplace failed  expected FP32, FP16 or BF16 input with matching storage options");
        return -1;
    }

    if (!across_spatial && !across_channel)
        return 0;

    if (!scale_data_cuda.gpu_data || scale_data_size < (channel_shared ? 1 : input_blob.c))
    {
        NCNN_LOGE("  *  CUDA Normalize inplace failed  missing or insufficient FP32 channel scales");
        return -1;
    }

    if (input_blob.elemsize == sizeof(float))
        return normalize_cuda_launch<float>(input_blob, cmd, opt);
    if (opt.use_bf16_storage)
        return normalize_cuda_launch<NormalizeStorage16<true>>(input_blob, cmd, opt);
    return normalize_cuda_launch<NormalizeStorage16<false>>(input_blob, cmd, opt);
}

template<class T>
int Normalize_cuda::normalize_cuda_launch(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Normalize inplace failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    int size = input_blob.w * input_blob.h * input_blob.d;
    int channels = input_blob.c;
    size_t cstep = input_blob.cstep;
    T* data = static_cast<T*>(input_blob.gpu_data);
    const float* scale = static_cast<const float*>(scale_data_cuda.gpu_data);
    // Owned buffers have aligned channels. External views can start at
    // an arbitrary element or have nonstandard gaps between channels.
    bool vectorized = size % 4 == 0 && (input_blob.refcount ||
        ((size_t)data % (4 * sizeof(T)) == 0 && cstep % 4 == 0));

    if (across_spatial && !across_channel)
    {
        constexpr int threads_per_block = 256;
        if (size <= 128)
            normalize_spatial_channel_kernel<32><<<channels, 32, 0, stream>>>(data, data, scale, cstep, size, eps, eps_mode, channel_shared);
        else if (vectorized && size <= threads_per_block * 4)
            normalize_spatial_cached_kernel<1><<<channels, threads_per_block, 0, stream>>>(data, scale, cstep, size, eps, eps_mode, channel_shared);
        else if (vectorized && size <= threads_per_block * 8)
            normalize_spatial_cached_kernel<2><<<channels, threads_per_block, 0, stream>>>(data, scale, cstep, size, eps, eps_mode, channel_shared);
        else if (vectorized && size <= threads_per_block * 16)
            normalize_spatial_cached_kernel<4><<<channels, threads_per_block, 0, stream>>>(data, scale, cstep, size, eps, eps_mode, channel_shared);
        else
            normalize_spatial_channel_kernel<threads_per_block><<<channels, threads_per_block, 0, stream>>>(data, data, scale, cstep, size, eps, eps_mode, channel_shared);
    }
    else if (!across_spatial && across_channel)
    {
        constexpr int threads_per_block = 128;
        constexpr int columns = 8;
        constexpr int rows = threads_per_block / columns;
        const int blocks_per_grid = (size - 1) / columns + 1;
        if (channels <= 8)
            normalize_channel_tile_kernel<threads_per_block, 8><<<(size - 1) / threads_per_block + 1, threads_per_block, 0, stream>>>(data, scale, cstep, channels, size, eps, eps_mode, channel_shared);
        else if (channels <= rows * 4)
            normalize_channel_tile_kernel<columns, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, scale, cstep, channels, size, eps, eps_mode, channel_shared);
        else if (channels <= rows * 8)
            normalize_channel_tile_kernel<columns, 8><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, scale, cstep, channels, size, eps, eps_mode, channel_shared);
        else
            normalize_channel_tile_kernel<columns, 0><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, scale, cstep, channels, size, eps, eps_mode, channel_shared);
    }
    else
    {
        constexpr int threads_per_block = 256;
        const size_t count = (size_t)(vectorized ? size / 4 : size) * channels;
        if (count <= threads_per_block * 2)
        {
            normalize_global_kernel<NormalizePhase::Single><<<1, threads_per_block, 0, stream>>>(
                data, scale, nullptr, cstep, channels, size, eps, eps_mode, channel_shared, vectorized);
        }
        else
        {
            CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
            if (!allocator)
            {
                NCNN_LOGE("  *  CUDA Normalize inplace failed  no stream workspace allocator");
                return -100;
            }
            CudaMat coeff_cuda(threads_per_block, sizeof(float), allocator);
            if (coeff_cuda.empty())
            {
                NCNN_LOGE("  *  CUDA Normalize inplace failed  FP32 partial sum allocation failed");
                return -100;
            }
            float* partials = static_cast<float*>(coeff_cuda.gpu_data);
            // Bound the partials by one block, so every block can reduce
            // them without a separate coefficient kernel.
            const size_t tiles = (count - 1) / threads_per_block + 1;
            int blocks_per_grid = tiles < threads_per_block ? (int)tiles : threads_per_block;
            static thread_local int cached_device = -1;
            static thread_local int max_cooperative_blocks = 0;
            int device;
            cudaError_t error = cudaGetDevice(&device);
            if (error != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Normalize inplace failed  device query failed  %s", cudaGetErrorString(error));
                return -1;
            }
            if (device != cached_device)
            {
                int cooperative_launch = 0;
                int multiprocessors = 0;
                int active_blocks = 0;
                error = cudaDeviceGetAttribute(&cooperative_launch, cudaDevAttrCooperativeLaunch, device);
                if (error == cudaSuccess && cooperative_launch)
                    error = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
                if (error == cudaSuccess && cooperative_launch)
                    error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks,
                        normalize_global_kernel<NormalizePhase::Cooperative, T>, threads_per_block, 0);
                if (error != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Normalize inplace failed  cooperative launch query failed  %s", cudaGetErrorString(error));
                    return -1;
                }
                max_cooperative_blocks = multiprocessors * active_blocks;
                cached_device = device;
            }
            if (max_cooperative_blocks > 0)
            {
                if (blocks_per_grid > max_cooperative_blocks)
                    blocks_per_grid = max_cooperative_blocks;

                float eps_arg = eps;
                int mode = eps_mode;
                int shared = channel_shared;
                void* args[] = {&data, &scale, &partials, &cstep, &channels, &size, &eps_arg, &mode, &shared, &vectorized};
                error = cudaLaunchCooperativeKernel(
                    reinterpret_cast<void*>(normalize_global_kernel<NormalizePhase::Cooperative, T>),
                    dim3(blocks_per_grid), dim3(threads_per_block), args, 0, stream);
                if (error != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Normalize inplace failed  cooperative kernel launch failed  %s", cudaGetErrorString(error));
                    return -1;
                }
            }
            else
            {
                normalize_global_kernel<NormalizePhase::Sum><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    data, scale, partials, cstep, channels, size, eps, eps_mode, channel_shared, vectorized);
                error = cudaGetLastError();
                if (error != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Normalize inplace failed  sum kernel launch failed  %s", cudaGetErrorString(error));
                    return -1;
                }
                normalize_global_kernel<NormalizePhase::Apply><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    data, scale, partials, cstep, channels, size, eps, eps_mode, channel_shared, vectorized);
            }
        }
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Normalize inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
