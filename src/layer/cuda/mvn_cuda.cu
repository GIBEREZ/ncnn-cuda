// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "mvn_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ float mvn_read(T value)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return __uint_as_float((unsigned int)value << 16);
        else
            return (float)value;
    }

    template<typename T>
    static __device__ __forceinline__ T mvn_write(float value)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
        else
            return (T)value;
    }

    // All participating blocks are full warps. Only active tensor values enter the sums.
    static __device__ __forceinline__ float block_sum(float value)
    {
        __shared__ float partial[32];
        const unsigned int lane = threadIdx.x & 31;
        const unsigned int warp = threadIdx.x >> 5;
        for (int offset = 16; offset; offset >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, offset);
        if (lane == 0)
            partial[warp] = value;
        __syncthreads();
        if (warp == 0)
        {
            value = lane < blockDim.x / 32 ? partial[lane] : 0.f;
            for (int offset = 16; offset; offset >>= 1)
                value += __shfl_down_sync(0xffffffffu, value, offset);
            if (lane == 0)
                partial[0] = value;
        }
        __syncthreads();
        const float sum = partial[0];
        __syncthreads();
        return sum;
    }

    template<typename T>
    static __global__ void mvn_kernel(const T* src, T* dst, int plane, size_t in_step, size_t out_step, int group, bool normalize, float eps)
    {
        const unsigned int first = blockIdx.x * group;
        const int count = plane * group;
        float sum = 0.f;
        for (int q = 0; q < group; ++q)
            for (unsigned int i = threadIdx.x; i < plane; i += blockDim.x)
                sum += mvn_read(src[(first + q) * in_step + i]);
        const float mean = block_sum(sum) / count;

        float scale = 1.f;
        if (normalize)
        {
            float squares = 0.f;
            for (int q = 0; q < group; ++q)
                for (unsigned int i = threadIdx.x; i < plane; i += blockDim.x)
                {
                    const float x = mvn_read(src[(first + q) * in_step + i]) - mean;
                    squares += x * x;
                }
            // NCNN adds epsilon outside the square root.
            scale = 1.f / (sqrtf(block_sum(squares) / count) + eps);
        }

        for (int q = 0; q < group; ++q)
            for (unsigned int i = threadIdx.x; i < plane; i += blockDim.x)
                dst[(first + q) * out_step + i] = mvn_write<T>((mvn_read(src[(first + q) * in_step + i]) - mean) * scale);
    }

    static __device__ __forceinline__ float mvn_warp_sum(float x)
    {
        for (int shift = 16; shift; shift >>= 1)
            x += __shfl_xor_sync(0xffffffffu, x, shift);
        return x;
    }

    // One warp keeps its complete channel in registers for short spatial planes.
    template<typename T>
    static __global__ void mvn_warp_kernel(const T* src, T* dst, int channels, int plane, size_t in_step, size_t out_step, bool normalize, float eps)
    {
        const unsigned int q = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        if (q >= channels)
            return;
        const int lane = threadIdx.x & 31;
        float x[4];
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int i = lane + j * 32;
            x[j] = i < plane ? mvn_read(src[q * in_step + i]) : 0.f;
            sum += x[j];
        }
        const float mean = mvn_warp_sum(sum) / plane;
        float squares = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            x[j] = lane + j * 32 < plane ? x[j] - mean : 0.f;
            squares += x[j] * x[j];
        }
        const float scale = normalize ? 1.f / (sqrtf(mvn_warp_sum(squares) / plane) + eps) : 1.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int i = lane + j * 32;
            if (i < plane)
                dst[q * out_step + i] = mvn_write<T>(x[j] * scale);
        }
    }

    template<bool padded>
    static __device__ __forceinline__ size_t mvn_offset(unsigned int i, unsigned int plane, size_t step)
    {
        if constexpr (padded)
            return i + (i / plane) * (step - plane);
        return i;
    }

    // Partition each long reduction into at most 256 tiles. Keep the centered
    // second moment to avoid cancellation on nearly constant inputs.
    template<typename T, bool padded>
    static __global__ void mvn_partial_kernel(const T* src, float2* stats, unsigned int plane, size_t step, unsigned int count,
                                              unsigned int span, unsigned int tiles, bool normalize)
    {
        const unsigned int group = blockIdx.x / tiles;
        const unsigned int begin = (blockIdx.x - group * tiles) * span;
        const unsigned int length = min(span, count - begin);
        src += group * step;
        float sum = 0.f;
        for (unsigned int j = threadIdx.x; j < length; j += blockDim.x)
            sum += mvn_read(src[mvn_offset<padded>(begin + j, plane, step)]);
        const float total = block_sum(sum);
        float m2 = 0.f;
        if (normalize)
        {
            const float mean = total / length;
            for (unsigned int j = threadIdx.x; j < length; j += blockDim.x)
            {
                const float x = mvn_read(src[mvn_offset<padded>(begin + j, plane, step)]) - mean;
                m2 += x * x;
            }
            m2 = block_sum(m2);
        }
        if (!threadIdx.x)
            stats[blockIdx.x] = make_float2(total, m2);
    }

    // Every block reads one small row of tile statistics. This avoids atomics
    // and a separate global reduction launch between the two passes.
    template<typename T, bool padded>
    static __global__ void mvn_apply_kernel(const T* src, T* dst, const float2* stats, unsigned int plane, size_t in_step, size_t out_step,
                                            unsigned int count, unsigned int span, unsigned int tiles, bool normalize, float eps)
    {
        const unsigned int group = blockIdx.x / tiles;
        const unsigned int begin = (blockIdx.x - group * tiles) * span;
        const unsigned int length = min(span, count - begin);
        const float2 local = threadIdx.x < tiles ? stats[group * tiles + threadIdx.x] : make_float2(0.f, 0.f);
        const float mean = block_sum(local.x) / count;
        float scale = 1.f;
        if (normalize)
        {
            float squares = 0.f;
            if (threadIdx.x < tiles)
            {
                const unsigned int n = min(span, count - threadIdx.x * span);
                const float delta = local.x / n - mean;
                squares = local.y + n * delta * delta;
            }
            scale = 1.f / (sqrtf(block_sum(squares) / count) + eps);
        }
        src += group * in_step;
        dst += group * out_step;
        for (unsigned int j = threadIdx.x; j < length; j += blockDim.x)
        {
            const unsigned int i = begin + j;
            const float x = mvn_read(src[mvn_offset<padded>(i, plane, in_step)]);
            dst[mvn_offset<padded>(i, plane, out_step)] = mvn_write<T>((x - mean) * scale);
        }
    }

    static int mvn_launch_status()
    {
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MVN forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

    template<typename T, bool padded>
    static int mvn_partitioned(const CudaMat& input_blob, CudaMat& output_blob, unsigned int plane, unsigned int groups, unsigned int count,
                               bool normalize, float eps, cudaStream_t stream, CudaAllocator* allocator)
    {
        const unsigned int threads_per_block = 256;
        const unsigned int span = std::max(1024u, ((count - 1) / (threads_per_block * threads_per_block) + 1) * threads_per_block);
        const unsigned int tiles = (count - 1) / span + 1;
        const unsigned int blocks_per_grid = groups * tiles;
        CudaMat workspace;
        workspace.create((int)blocks_per_grid, sizeof(float2), allocator);
        if (workspace.empty())
        {
            NCNN_LOGE("  *  CUDA MVN forward failed  tile statistics allocation failed");
            return -100;
        }
        const T* src = (const T*)input_blob.gpu_data;
        float2* stats = (float2*)workspace.gpu_data;
        mvn_partial_kernel<T, padded><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            src, stats, plane, input_blob.cstep, count, span, tiles, normalize);
        const int ret = mvn_launch_status();
        if (ret != 0)
            return ret;
        mvn_apply_kernel<T, padded><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            src, (T*)output_blob.gpu_data, stats, plane, input_blob.cstep, output_blob.cstep, count, span, tiles, normalize, eps);
        return mvn_launch_status();
    }

    template<typename T>
    static int mvn_launch(const CudaMat& input_blob, CudaMat& output_blob, bool normalize, bool across, float eps, cudaStream_t stream, CudaAllocator* allocator)
    {
        const unsigned int plane = input_blob.w * input_blob.h * input_blob.d;
        const unsigned int group = across ? input_blob.c : 1;
        const unsigned int groups = input_blob.c / group;
        const unsigned int count = plane * group;
        if ((across && count >= 4096) || (count >= 16384 && groups <= 64))
        {
            if (across && (plane != input_blob.cstep || plane != output_blob.cstep))
                return mvn_partitioned<T, true>(input_blob, output_blob, plane, groups, count, normalize, eps, stream, allocator);
            return mvn_partitioned<T, false>(input_blob, output_blob, plane, groups, count, normalize, eps, stream, allocator);
        }
        const T* src = (const T*)input_blob.gpu_data;
        T* dst = (T*)output_blob.gpu_data;
        if (!across && plane <= 128)
        {
            const unsigned int threads_per_block = 128;
            const unsigned int blocks_per_grid = (groups + 3) / 4;
            mvn_warp_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                src, dst, groups, plane, input_blob.cstep, output_blob.cstep, normalize, eps);
        }
        else
        {
            const unsigned int threads_per_block = plane <= 32 ? 32 : plane <= 128 ? 128 : 256;
            const unsigned int blocks_per_grid = groups;
            mvn_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                src, dst, plane, input_blob.cstep, output_blob.cstep, group, normalize, eps);
        }
        return mvn_launch_status();
    }

    int mvn_cuda(const CudaMat& input_blob, CudaMat& output_blob, bool normalize, bool across, float eps, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MVN forward failed  get_stream returned %d", ret);
            return ret;
        }
        CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        if (input_blob.elemsize == 4u)
            return mvn_launch<float>(input_blob, output_blob, normalize, across, eps, stream, allocator);
        if (opt.use_bf16_storage)
            return mvn_launch<unsigned short>(input_blob, output_blob, normalize, across, eps, stream, allocator);
        return mvn_launch<__half>(input_blob, output_blob, normalize, across, eps, stream, allocator);
    }

} // namespace ncnn

#endif // NCNN_CUDA
