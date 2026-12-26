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
    __global__ static void argmax_kernel(const float* input, int count, int plane, int gap, float* output, int topk, int out_max_val)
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
                if (out_max_val)
                    output[rank] = winner.value;
                output[(out_max_val ? topk : 0) + rank] = (float)winner.index;
            }
            __syncthreads();
            limit = previous;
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
        if (input_blob.c > 1 && gap)
            argmax_kernel<threads_per_block, true><<<1, threads_per_block, 0, stream>>>(input, count, plane, gap, output, topk, out_max_val);
        else
            argmax_kernel<threads_per_block, false><<<1, threads_per_block, 0, stream>>>(input, count, plane, gap, output, topk, out_max_val);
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
