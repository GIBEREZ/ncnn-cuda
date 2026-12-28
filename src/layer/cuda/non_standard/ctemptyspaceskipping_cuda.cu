// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctemptyspaceskipping_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <cfloat>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTEmptySpaceSkippingParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctemptyspaceskipping_invalid_value()
    {
        return __uint_as_float(CTEmptySpaceSkippingParamErrorBits);
    }

    static __device__ inline bool ctemptyspaceskipping_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTEmptySpaceSkippingParamErrorBits;
    }

    static constexpr int CTEmptySpaceSkippingBrickSize = 8;

    static __host__ __device__ inline int ctemptyspaceskipping_brick_count(int N)
    {
        return (N - 1) / CTEmptySpaceSkippingBrickSize + 1;
    }

    static constexpr int ctemptyspaceskipping_brick_threads = 128;
    static constexpr int ctemptyspaceskipping_padded_brick_size = CTEmptySpaceSkippingBrickSize + 2;

    // Include one neighboring voxel on each face and test the entire HU interval.
    // This preserves thin peaks and visible tissue interpolated across brick boundaries.
    static __global__ void ctemptyspaceskipping_kernel(CTEmptySpaceSkippingVolume V, float* Map, const float* Range)
    {
        const auto& G = V.Grid;
        const int NX = ctemptyspaceskipping_brick_count(G.W);
        const int NY = ctemptyspaceskipping_brick_count(G.H);
        const int Id = blockIdx.x;
        const int X0 = (Id % NX) * CTEmptySpaceSkippingBrickSize - 1;
        const int Y0 = (Id / NX % NY) * CTEmptySpaceSkippingBrickSize - 1;
        const int Z0 = (Id / NX / NY) * CTEmptySpaceSkippingBrickSize - 1;
        const int T = threadIdx.x;

        // Each block emits one flag and takes the same validity branch before reduction.
        const float MinHU = Range ? Range[0] : V.MinHU;
        const float Window = (Range ? Range[1] : V.MaxHU) - MinHU;
        if (!(Window > 0.f) || !isfinite(Window) || !isfinite(1.f / Window) ||
            ctemptyspaceskipping_invalid_input(V.Table) || ctemptyspaceskipping_invalid_input(G.Data))
        {
            if (T == 0)
                Map[Id] = ctemptyspaceskipping_invalid_value();
            return;
        }

        __shared__ float Minimum[ctemptyspaceskipping_brick_threads], Maximum[ctemptyspaceskipping_brick_threads];
        float Lo = FLT_MAX, Hi = -FLT_MAX;
        for (int I = T; I < ctemptyspaceskipping_padded_brick_size * ctemptyspaceskipping_padded_brick_size * ctemptyspaceskipping_padded_brick_size; I += ctemptyspaceskipping_brick_threads)
        {
            const int X = X0 + I % ctemptyspaceskipping_padded_brick_size;
            const int Y = Y0 + I / ctemptyspaceskipping_padded_brick_size % ctemptyspaceskipping_padded_brick_size;
            const int Z = Z0 + I / (ctemptyspaceskipping_padded_brick_size * ctemptyspaceskipping_padded_brick_size);
            if (X < 0 || Y < 0 || Z < 0 || X >= G.W || Y >= G.H || Z >= G.D)
                continue;
            const float HU = G.Data[(Z * G.H + Y) * G.W + X];
            if (isfinite(HU))
            {
                Lo = fminf(Lo, HU);
                Hi = fmaxf(Hi, HU);
            }
        }
        Minimum[T] = Lo;
        Maximum[T] = Hi;
        __syncthreads();
        for (int N = ctemptyspaceskipping_brick_threads / 2; N > 0; N /= 2)
        {
            if (T < N)
            {
                Minimum[T] = fminf(Minimum[T], Minimum[T + N]);
                Maximum[T] = fmaxf(Maximum[T], Maximum[T + N]);
            }
            __syncthreads();
        }
        const float InvRange = 1.f / Window;
        const int First = __float2int_rd(__saturatef((Minimum[0] - MinHU) * InvRange) * V.Last);
        const int Last = __float2int_ru(__saturatef((Maximum[0] - MinHU) * InvRange) * V.Last);
        int Visible = 0;
        for (int I = First + T; I <= Last; I += ctemptyspaceskipping_brick_threads)
        {
            if (V.Table[4 * I + 3] > 0.f)
            {
                Visible = 1;
                break;
            }
        }
        const int AnyVisible = __syncthreads_or(Visible);
        if (T == 0)
            Map[Id] = AnyVisible ? 1.f : 0.f;
    }

    int ctemptyspaceskipping_cuda(const CTEmptySpaceSkippingVolume& volume, CudaMat& output_blob, const float* range, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  get_stream returned %d", ret);
            return ret;
        }

        const auto& grid = volume.Grid;
        const int count = ctemptyspaceskipping_brick_count(grid.W) * ctemptyspaceskipping_brick_count(grid.H) * ctemptyspaceskipping_brick_count(grid.D);
        const int threads_per_block = ctemptyspaceskipping_brick_threads;
        const int blocks_per_grid = count;
        ctemptyspaceskipping_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            volume, static_cast<float*>(output_blob.gpu_data), range);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTEmptySpaceSkipping forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
