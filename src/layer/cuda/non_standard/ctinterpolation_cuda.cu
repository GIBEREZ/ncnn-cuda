// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctinterpolation_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    struct CTInterpolationGrid
    {
        const float* Data;
        int W, H, D;
        CTInterpolationVector InverseSpacing;
    };

    // The kernel fills InverseSpacing before sampling.
    static CTInterpolationGrid ctinterpolation_make_grid(const void* Data, int W, int H, int D)
    {
        return {static_cast<const float*>(Data), W, H, D, {}};
    }

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTInterpolationParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctinterpolation_invalid_value()
    {
        return __uint_as_float(CTInterpolationParamErrorBits);
    }

    static __device__ inline bool ctinterpolation_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTInterpolationParamErrorBits;
    }

    static __device__ inline bool ctinterpolation_valid_flag(float value)
    {
        return value == 0.f || value == 1.f;
    }

    static __device__ inline CTInterpolationVector ctinterpolation_inverse_spacing(CTInterpolationVector S)
    {
        return {1.f / S.X, 1.f / S.Y, 1.f / S.Z};
    }

    // Extend the nearest center across the half-voxel margin at each face.
    static __device__ inline CTInterpolationVector ctinterpolation_to_index(const CTInterpolationGrid& G, CTInterpolationVector Pmm)
    {
        return {Pmm.X * G.InverseSpacing.X, Pmm.Y * G.InverseSpacing.Y, Pmm.Z * G.InverseSpacing.Z};
    }

    static __device__ inline CTInterpolationVector ctinterpolation_clamp_index(const CTInterpolationGrid& G, CTInterpolationVector Q)
    {
        return {fminf(fmaxf(Q.X, 0.f), float(G.W - 1)), fminf(fmaxf(Q.Y, 0.f), float(G.H - 1)),
            fminf(fmaxf(Q.Z, 0.f), float(G.D - 1))};
    }

    static __device__ inline float ctinterpolation_blend(float A, float B, float T)
    {
        return T == 0.f ? A : fmaf(T, B - A, A);
    }

    static __device__ inline float ctinterpolation_sample_index(const CTInterpolationGrid& G, CTInterpolationVector Q, bool Nearest)
    {
        const auto I = ctinterpolation_clamp_index(G, Q);
        const float Bias = Nearest ? 0.5f : 0.f;
        const int X = min(__float2uint_rd(I.X + Bias), unsigned(G.W - 1));
        const int Y = min(__float2uint_rd(I.Y + Bias), unsigned(G.H - 1));
        const int Z = min(__float2uint_rd(I.Z + Bias), unsigned(G.D - 1));
        const float* V = G.Data + (Z * G.H + Y) * G.W + X;
        if (Nearest)
            return V[0];

        const int Dx = X + 1 < G.W ? 1 : 0;
        const int Dy = Y + 1 < G.H ? G.W : 0;
        const int Dz = Z + 1 < G.D ? G.W * G.H : 0;
        const float Tx = I.X - X, Ty = I.Y - Y;
        const float A = ctinterpolation_blend(ctinterpolation_blend(V[0], V[Dx], Tx), ctinterpolation_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        V += Dz;
        const float B = ctinterpolation_blend(ctinterpolation_blend(V[0], V[Dx], Tx), ctinterpolation_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        return ctinterpolation_blend(A, B, I.Z - Z);
    }

    static __device__ inline float ctinterpolation_sample_or_fill(const CTInterpolationGrid& G, CTInterpolationVector Pmm, bool Nearest, float FillHU)
    {
        const auto Q = ctinterpolation_to_index(G, Pmm);
        if (Q.X >= -0.5f && Q.X <= G.W - 0.5f && Q.Y >= -0.5f && Q.Y <= G.H - 0.5f &&
            Q.Z >= -0.5f && Q.Z <= G.D - 0.5f)
            return ctinterpolation_sample_index(G, Q, Nearest);
        return FillHU;
    }

    // Each row stores a local position. Return the fill value for invalid coordinates.
    static __global__ void ctinterpolation_kernel(CTInterpolationGrid Grid, CTInterpolationVector Spacing, const float* PointsMm, int Count,
        bool Nearest, float FillHU, const float* Params, float* Output)
    {
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Count)
            return;
        if (ctinterpolation_invalid_input(Grid.Data) || ctinterpolation_invalid_input(PointsMm))
        {
            Output[I] = ctinterpolation_invalid_value();
            return;
        }
        if (Params)
        {
            if (!ctinterpolation_valid_flag(Params[0]))
            {
                Output[I] = ctinterpolation_invalid_value();
                return;
            }
            Nearest = Params[0] != 0.f;
        }

        Grid.InverseSpacing = ctinterpolation_inverse_spacing(Spacing);
        const float* P = PointsMm + 3 * I;
        Output[I] = ctinterpolation_sample_or_fill(Grid, {P[0], P[1], P[2]}, Nearest, FillHU);
    }

    int ctinterpolation_cuda(const CudaMat& volume, const CudaMat& points, CudaMat& output_blob,
        CTInterpolationVector spacing, bool nearest, float fill_hu, const float* params, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTInterpolation forward failed  get_stream returned %d", ret);
            return ret;
        }

        const auto grid = ctinterpolation_make_grid(volume.gpu_data, volume.w, volume.h, volume.d);
        const int threads_per_block = 256;
        const int blocks_per_grid = (points.h - 1) / threads_per_block + 1;
        ctinterpolation_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(grid, spacing,
            static_cast<const float*>(points.gpu_data), points.h, nearest, fill_hu, params,
            static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTInterpolation forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
