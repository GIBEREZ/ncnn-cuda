// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "argmax_cuda.h"

#if NCNN_CUDA

#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    // Keep signed byte codes integral throughout selection and merging.
    template<typename T>
    struct ArgMaxEntry
    {
        using Value = typename std::conditional<std::is_same<T, signed char>::value, signed char, float>::type;
        Value value;
        int index;
    };

    // Match the CPU's descending std::pair<float, int> order, including ties.
    struct ArgMaxBetter
    {
        template<typename T>
        __device__ ArgMaxEntry<T> operator()(ArgMaxEntry<T> a, ArgMaxEntry<T> b) const
        {
            if (a.index < 0)
                return b;
            if (b.index < 0)
                return a;
            return a.value > b.value || (a.value == b.value && a.index > b.index) ? a : b;
        }
    };

    template<typename T>
    static __device__ __forceinline__ auto argmax_load(T x)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return __uint_as_float((unsigned int)x << 16);
        else if constexpr (std::is_same<T, signed char>::value)
            return x;
        else
            return (float)x;
    }

    template<typename T>
    static __device__ __forceinline__ void argmax_write(ArgMaxEntry<T> winner, int rank, int topk, int out_max_val, float* output, ArgMaxEntry<T>* partials)
    {
        if (partials)
            partials[rank * gridDim.x + blockIdx.x] = winner;
        else
        {
            if (out_max_val)
                output[rank] = winner.value;
            output[(out_max_val ? topk : 0) + rank] = (float)winner.index;
        }
    }

    // For dense tiles, load each element once and remove just the winning
    // index from the registers. A partial final tile may run out of entries.
    template<int threads_per_block, typename T>
    static __global__ void argmax_tile_kernel(const T* input, int count, float* output, int topk, int out_max_val, ArgMaxEntry<T>* partials)
    {
        typedef cub::BlockReduce<ArgMaxEntry<T>, threads_per_block> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ int selected;

        ArgMaxEntry<T> entries[4];
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const int index = (blockIdx.x * 4 + j) * threads_per_block + threadIdx.x;
            entries[j] = index < count ? ArgMaxEntry<T>{argmax_load(input[index]), index} : ArgMaxEntry<T>{0, -1};
        }

        for (int rank = 0; rank < topk; rank++)
        {
            const ArgMaxEntry<T> left = ArgMaxBetter()(entries[0], entries[1]);
            const ArgMaxEntry<T> right = ArgMaxBetter()(entries[2], entries[3]);
            const ArgMaxEntry<T> winner = BlockReduce(storage).Reduce(ArgMaxBetter()(left, right), ArgMaxBetter());
            if (threadIdx.x == 0)
            {
                selected = winner.index;
                argmax_write(winner, rank, topk, out_max_val, output, partials);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 4; j++)
                if (entries[j].index == selected)
                    entries[j].index = -1;
        }
    }

    template<int threads_per_block, bool padded, typename T>
    __global__ static void argmax_kernel(const T* input, int count, int plane, int gap, float* output, int topk, int out_max_val, ArgMaxEntry<T>* partials)
    {
        typedef cub::BlockReduce<ArgMaxEntry<T>, threads_per_block> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ ArgMaxEntry<T> previous;

        // Select the next distinct (value, index) below the preceding winner.
        ArgMaxEntry<T> limit = {0, -1};
        for (int rank = 0; rank < topk; rank++)
        {
            ArgMaxEntry<T> best = {0, -1};
            for (unsigned int i = blockIdx.x * threads_per_block + threadIdx.x; i < count; i += gridDim.x * threads_per_block)
            {
                // Skip storage padding but report the CPU FP32 Mat position.
                const int q = padded ? (int)i / plane : 0;
                const int index = (int)i + q * ((-plane) & 3);
                const ArgMaxEntry<T> entry = {argmax_load(input[i + q * gap]), index};
                if (rank && (entry.value > limit.value || (entry.value == limit.value && entry.index >= limit.index)))
                    continue;
                best = ArgMaxBetter()(best, entry);
            }

            const ArgMaxEntry<T> winner = BlockReduce(storage).Reduce(best, ArgMaxBetter());
            if (threadIdx.x == 0)
            {
                previous = winner;
                argmax_write(winner, rank, topk, out_max_val, output, partials);
            }
            __syncthreads();
            limit = previous;
        }
    }

    // Each thread owns one sorted list. Only the winning list advances.
    template<int threads_per_block, typename T>
    __global__ static void argmax_merge_kernel(const ArgMaxEntry<T>* partials, int lists, float* output, int topk, int out_max_val)
    {
        typedef cub::BlockReduce<ArgMaxEntry<T>, threads_per_block> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ int selected;
        int next = threadIdx.x;
        ArgMaxEntry<T> candidate = {0, -1};
        if (next < lists)
            candidate = partials[next];

        for (int rank = 0; rank < topk; rank++)
        {
            const ArgMaxEntry<T> winner = BlockReduce(storage).Reduce(candidate, ArgMaxBetter());
            if (threadIdx.x == 0)
            {
                selected = winner.index;
                argmax_write<T>(winner, rank, topk, out_max_val, output, nullptr);
            }
            __syncthreads();
            if (rank + 1 < topk && candidate.index == selected)
            {
                next += lists;
                candidate = partials[next];
            }
        }
    }

    template<typename T>
    static int argmax_launch(const CudaMat& input_blob, CudaMat& output_blob, int topk, int out_max_val,
                             cudaStream_t stream, CudaAllocator* allocator)
    {
        const int threads_per_block = 256;
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        const int count = plane * input_blob.c;
        float* output = static_cast<float*>(output_blob.gpu_data);
        // The merge owns one list per thread. Tiling is useful only if the
        // input fits that many tiles and each tile is free of channel gaps.
        const int tile_size = 4 * threads_per_block;
        const bool dense = input_blob.c == 1 || (input_blob.cstep == plane && !(plane & 3));
        const bool partitioned = count >= 8192 && topk <= 32;
        const bool tiled = dense && (count <= tile_size || (partitioned && count <= tile_size * threads_per_block));
        int blocks_per_grid = 1;
        CudaMat workspace;
        if (partitioned)
        {
            blocks_per_grid = tiled ? (count + tile_size - 1) / tile_size : count / threads_per_block;
            if (blocks_per_grid > threads_per_block)
                blocks_per_grid = threads_per_block;
            if (allocator)
                workspace.create(blocks_per_grid * topk, sizeof(ArgMaxEntry<T>), allocator);
            if (workspace.empty())
            {
                NCNN_LOGE("  *  CUDA ArgMax forward failed  partial top-k allocation failed");
                return -100;
            }
        }
        ArgMaxEntry<T>* partials = static_cast<ArgMaxEntry<T>*>(workspace.gpu_data);
        const int gap = (int)input_blob.cstep - plane;
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        if (tiled)
            argmax_tile_kernel<threads_per_block><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, count, output, topk, out_max_val, partials);
        else if (input_blob.c > 1 && (gap || (plane & 3)))
            argmax_kernel<threads_per_block, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, count, plane, gap, output, topk, out_max_val, partials);
        else
            argmax_kernel<threads_per_block, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, count, plane, gap, output, topk, out_max_val, partials);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ArgMax forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        if (partials)
        {
            argmax_merge_kernel<threads_per_block><<<1, threads_per_block, 0, stream>>>(partials, blocks_per_grid, output, topk, out_max_val);
            err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA ArgMax forward failed  top-k merge launch failed  %s", cudaGetErrorString(err));
                return -1;
            }
        }
        return 0;
    }

    int argmax_cuda(const CudaMat& input_blob, CudaMat& output_blob, int topk, int out_max_val, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ArgMax forward failed  get_stream returned %d", ret);
            return ret;
        }

        CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        if (input_blob.elemsize == sizeof(float))
            return argmax_launch<float>(input_blob, output_blob, topk, out_max_val, stream, allocator);
        if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            return argmax_launch<unsigned short>(input_blob, output_blob, topk, out_max_val, stream, allocator);
        if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            return argmax_launch<__half>(input_blob, output_blob, topk, out_max_val, stream, allocator);
#if NCNN_INT8
        if (input_blob.elemsize == 1u && opt.use_int8_storage)
            return argmax_launch<signed char>(input_blob, output_blob, topk, out_max_val, stream, allocator);
#endif
        NCNN_LOGE("  *  CUDA ArgMax forward failed  expected FP32, FP16, BF16 or INT8 with matching storage options");
        return -1;
    }

} // namespace ncnn

#endif // NCNN_CUDA
