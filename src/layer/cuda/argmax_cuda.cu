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

    template<int threads_per_block>
    __global__ static void argmax_kernel(const float* input, int count, float* output, int topk, int out_max_val)
    {
        typedef cub::BlockReduce<ArgMaxEntry, threads_per_block> BlockReduce;
        __shared__ typename BlockReduce::TempStorage storage;
        __shared__ ArgMaxEntry previous;

        // Select the next distinct (value, index) below the preceding winner.
        ArgMaxEntry limit = {0.f, -1};
        for (int rank = 0; rank < topk; rank++)
        {
            ArgMaxEntry best = {0.f, -1};
            for (unsigned int i = threadIdx.x; i < count; i += threads_per_block)
            {
                const ArgMaxEntry entry = {input[i], (int)i};
                if (rank && (entry.value > limit.value || (entry.value == limit.value && entry.index >= limit.index)))
                    continue;
                best = ArgMaxBetter()(best, entry);
            }

            const ArgMaxEntry winner = BlockReduce(storage).Reduce(best, ArgMaxBetter());
            if (threadIdx.x == 0)
            {
                previous = winner;
                if (out_max_val)
                    output[rank] = winner.value;
                output[(out_max_val ? topk : 0) + rank] = (float)winner.index;
            }
            __syncthreads();
            limit = previous;
        }
    }

    int argmax_cuda(const CudaMat& input_blob, CudaMat& output_blob, int topk, int out_max_val)
    {
        const int threads_per_block = 256;
        argmax_kernel<threads_per_block><<<1, threads_per_block>>>(
            static_cast<const float*>(input_blob.gpu_data), input_blob.total(),
            static_cast<float*>(output_blob.gpu_data), topk, out_max_val);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ArgMax forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
