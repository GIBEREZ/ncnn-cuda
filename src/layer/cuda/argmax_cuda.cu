// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "argmax_cuda.h"

#if NCNN_CUDA

#include <cub/block/block_reduce.cuh>

namespace ncnn {

    struct ArgMaxEntry
    {
        float value;
        int index;
    };

    // Match the CPU's descending std::pair<float, int> order, including ties.
    struct ArgMaxBetter
    {
        __device__ ArgMaxEntry operator()(ArgMaxEntry a, ArgMaxEntry b) const
        {
            if (a.index < 0)
                return b;
            if (b.index < 0)
                return a;
            return a.value > b.value || (a.value == b.value && a.index > b.index) ? a : b;
        }
    };

    template<int threads_per_block, bool padded>
    __global__ static void argmax_kernel(const float* input, int count, int plane, int gap, float* output, int topk, int out_max_val, ArgMaxEntry* partials)
    {
        typedef cub::BlockReduce<ArgMaxEntry, threads_per_block> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ ArgMaxEntry previous;

        // Select the next distinct (value, index) below the preceding winner.
        ArgMaxEntry limit = {0.f, -1};
        for (int rank = 0; rank < topk; rank++)
        {
            ArgMaxEntry best = {0.f, -1};
            for (unsigned int i = blockIdx.x * threads_per_block + threadIdx.x; i < count; i += gridDim.x * threads_per_block)
            {
                // Upload skips channel padding. Preserve the physical NCNN index for ties and output.
                const int index = padded ? (int)i + (int)i / plane * gap : (int)i;
                const ArgMaxEntry entry = {input[index], index};
                if (rank && (entry.value > limit.value || (entry.value == limit.value && entry.index >= limit.index)))
                    continue;
                best = ArgMaxBetter()(best, entry);
            }

            const ArgMaxEntry winner = BlockReduce(storage).Reduce(best, ArgMaxBetter());
            if (threadIdx.x == 0)
            {
                previous = winner;
                if (partials)
                    partials[rank * gridDim.x + blockIdx.x] = winner;
                else
                {
                    if (out_max_val)
                        output[rank] = winner.value;
                    output[(out_max_val ? topk : 0) + rank] = (float)winner.index;
                }
            }
            __syncthreads();
            limit = previous;
        }
    }

    // Each thread owns one sorted list. Only the winning list advances.
    template<int threads_per_block>
    __global__ static void argmax_merge_kernel(const ArgMaxEntry* partials, int lists, float* output, int topk, int out_max_val)
    {
        typedef cub::BlockReduce<ArgMaxEntry, threads_per_block> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ int selected;
        int next = threadIdx.x;
        ArgMaxEntry candidate = {0.f, -1};
        if (next < lists)
            candidate = partials[next];

        for (int rank = 0; rank < topk; rank++)
        {
            const ArgMaxEntry winner = BlockReduce(storage).Reduce(candidate, ArgMaxBetter());
            if (threadIdx.x == 0)
            {
                selected = winner.index;
                if (out_max_val)
                    output[rank] = winner.value;
                output[(out_max_val ? topk : 0) + rank] = (float)winner.index;
            }
            __syncthreads();
            if (rank + 1 < topk && candidate.index == selected)
            {
                next += lists;
                candidate = partials[next];
            }
        }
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

        const int threads_per_block = 256;
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        const int count = plane * input_blob.c;
        const int gap = (int)input_blob.cstep - plane;
        const float* input = static_cast<const float*>(input_blob.gpu_data);
        float* output = static_cast<float*>(output_blob.gpu_data);
        // Give every list at least a full block of valid elements. No value
        // below a partition's first topk entries can enter the global topk.
        int blocks_per_grid = 1;
        CudaMat workspace;
        if (count >= 8192 && topk <= 32)
        {
            blocks_per_grid = count / threads_per_block;
            if (blocks_per_grid > threads_per_block)
                blocks_per_grid = threads_per_block;
            CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
            if (allocator)
                workspace.create(blocks_per_grid * topk, sizeof(ArgMaxEntry), allocator);
            if (workspace.empty())
            {
                NCNN_LOGE("  *  CUDA ArgMax forward failed  partial top-k allocation failed");
                return -100;
            }
        }
        ArgMaxEntry* partials = static_cast<ArgMaxEntry*>(workspace.gpu_data);
        if (input_blob.c > 1 && gap)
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

} // namespace ncnn

#endif // NCNN_CUDA
