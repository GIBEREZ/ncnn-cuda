// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctrayjitter_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTRayJitterParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctrayjitter_invalid_value()
    {
        return __uint_as_float(CTRayJitterParamErrorBits);
    }

    // Use a consistent phase per ray while preserving the integration interval.
    static __device__ inline float ctrayjitter_jitter(unsigned int Pixel, unsigned int Seed)
    {
        unsigned int Hash = Pixel + 0x9e3779b9u * (Seed + 1u);
        Hash = (Hash ^ (Hash >> 16)) * 0x7feb352du;
        Hash = (Hash ^ (Hash >> 15)) * 0x846ca68bu;
        Hash ^= Hash >> 16;
        return float(Hash >> 8) * (1.f / 16777216.f);
    }

    static __global__ void ctrayjitter_kernel(int Count, unsigned int Seed, const float* FrameSeed, float* Output)
    {
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Count)
            return;
        if (FrameSeed)
        {
            const float Value = FrameSeed[0];
            if (!(Value >= 0.f && Value < 4294967296.f && Value == floorf(Value)))
            {
                Output[I] = ctrayjitter_invalid_value();
                return;
            }
            Seed = static_cast<unsigned int>(Value);
        }
        Output[I] = ctrayjitter_jitter(I, Seed);
    }

    int ctrayjitter_cuda(CudaMat& output_blob, unsigned int seed, const float* frame_seed, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTRayJitter forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = output_blob.w * output_blob.h;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        ctrayjitter_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            count, seed, frame_seed, static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTRayJitter forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
