// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctgradient_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    struct CTGradientGrid
    {
        const float* Data;
        int W, H, D;
        CTGradientVector InverseSpacing;
    };

    static __device__ inline bool ctgradient_spatial_finite(float value)
    {
        return isfinite(value);
    }

    static __device__ inline bool ctgradient_finite(CTGradientVector V)
    {
        return ctgradient_spatial_finite(V.X) && ctgradient_spatial_finite(V.Y) && ctgradient_spatial_finite(V.Z);
    }

    static __device__ inline bool ctgradient_valid_spacing(CTGradientVector S)
    {
        return ctgradient_finite(S) && S.X > 0.f && S.Y > 0.f && S.Z > 0.f &&
            ctgradient_finite({1.f / S.X, 1.f / S.Y, 1.f / S.Z});
    }

    // The kernel fills InverseSpacing before sampling.
    static CTGradientGrid ctgradient_make_grid(const void* Data, int W, int H, int D)
    {
        return {static_cast<const float*>(Data), W, H, D, {}};
    }

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTGradientParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctgradient_invalid_value()
    {
        return __uint_as_float(CTGradientParamErrorBits);
    }

    static __device__ inline bool ctgradient_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTGradientParamErrorBits;
    }

    static __device__ inline CTGradientVector ctgradient_inverse_spacing(CTGradientVector S)
    {
        return {1.f / S.X, 1.f / S.Y, 1.f / S.Z};
    }

    static __device__ inline CTGradientVector ctgradient_clamp_index(const CTGradientGrid& G, CTGradientVector Q)
    {
        return {fminf(fmaxf(Q.X, 0.f), float(G.W - 1)), fminf(fmaxf(Q.Y, 0.f), float(G.H - 1)),
            fminf(fmaxf(Q.Z, 0.f), float(G.D - 1))};
    }

    static __device__ inline float ctgradient_blend(float A, float B, float T)
    {
        return T == 0.f ? A : fmaf(T, B - A, A);
    }

    static __device__ inline float ctgradient_sample_index(const CTGradientGrid& G, CTGradientVector Q, bool Nearest)
    {
        const auto I = ctgradient_clamp_index(G, Q);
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
        const float A = ctgradient_blend(ctgradient_blend(V[0], V[Dx], Tx), ctgradient_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        V += Dz;
        const float B = ctgradient_blend(ctgradient_blend(V[0], V[Dx], Tx), ctgradient_blend(V[Dy], V[Dy + Dx], Tx), Ty);
        return ctgradient_blend(A, B, I.Z - Z);
    }

    // Use one-sided differences at the boundary and zero for singleton axes.
    static __device__ inline float ctgradient_derivative(const CTGradientGrid& G, CTGradientVector I, CTGradientVector Axis,
        float T, int Size, float InverseSpacing, bool Nearest)
    {
        if (Size == 1)
            return 0.f;
        const float L = fminf(T, 1.f);
        const float R = fminf(float(Size - 1) - T, 1.f);
        const float A = ctgradient_sample_index(G, {I.X - L * Axis.X, I.Y - L * Axis.Y, I.Z - L * Axis.Z}, Nearest);
        const float B = ctgradient_sample_index(G, {I.X + R * Axis.X, I.Y + R * Axis.Y, I.Z + R * Axis.Z}, Nearest);
        return (B - A) * (InverseSpacing / (L + R));
    }

    static __device__ inline CTGradientVector ctgradient_at_index(const CTGradientGrid& G, CTGradientVector I, bool Nearest)
    {
        return {ctgradient_derivative(G, I, {1, 0, 0}, I.X, G.W, G.InverseSpacing.X, Nearest),
                ctgradient_derivative(G, I, {0, 1, 0}, I.Y, G.H, G.InverseSpacing.Y, Nearest),
                ctgradient_derivative(G, I, {0, 0, 1}, I.Z, G.D, G.InverseSpacing.Z, Nearest)};
    }

    // All derivative samples lie at voxel centers so nearest sampling is sufficient.
    static __global__ void ctgradient_kernel(CTGradientGrid Grid, CTGradientVector Spacing, const float* Params,
        float* Output, int ChannelStride)
    {
        __shared__ CTGradientVector Inverse;
        __shared__ bool Valid;
        if (threadIdx.x == 0)
        {
            if (Params)
                Spacing = {Params[0], Params[1], Params[2]};
            Valid = ctgradient_valid_spacing(Spacing);
            if (Valid)
                Inverse = ctgradient_inverse_spacing(Spacing);
        }
        __syncthreads();
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Grid.W * Grid.H * Grid.D)
            return;
        if (!Valid || ctgradient_invalid_input(Grid.Data))
        {
            Output[I] = Output[I + ChannelStride] = Output[I + 2 * ChannelStride] = ctgradient_invalid_value();
            return;
        }
        Grid.InverseSpacing = Inverse;

        const CTGradientVector Index{float(I % Grid.W), float(I / Grid.W % Grid.H), float(I / (Grid.W * Grid.H))};
        const auto G = ctgradient_at_index(Grid, Index, true);
        Output[I] = G.X;
        Output[I + ChannelStride] = G.Y;
        Output[I + 2 * ChannelStride] = G.Z;
    }

    int ctgradient_cuda(const CudaMat& input_blob, CudaMat& output_blob, CTGradientVector spacing,
        const float* params, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTGradient forward failed  get_stream returned %d", ret);
            return ret;
        }

        const auto Grid = ctgradient_make_grid(input_blob.gpu_data, input_blob.w, input_blob.h, input_blob.d);
        const int Count = Grid.W * Grid.H * Grid.D;
        const int threads_per_block = 256;
        const int blocks_per_grid = (Count - 1) / threads_per_block + 1;
        ctgradient_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            Grid, spacing, params, static_cast<float*>(output_blob.gpu_data), static_cast<int>(output_blob.cstep));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTGradient forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
