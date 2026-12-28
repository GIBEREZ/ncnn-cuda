// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctgradientopacity_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTGradientOpacityParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctgradientopacity_invalid_value()
    {
        return __uint_as_float(CTGradientOpacityParamErrorBits);
    }

    static __device__ inline bool ctgradientopacity_invalid_input(const float* data)
    {
        return data && __float_as_uint(data[0]) == CTGradientOpacityParamErrorBits;
    }

    static __device__ inline float ctgradientopacity_evaluate(const CTGradientOpacityPoint* Points, int Count, float3 Gradient)
    {
        if (!Count)
            return 1.f;
        const float M = norm3df(Gradient.x, Gradient.y, Gradient.z);
        if (!isfinite(M))
            return 0.f;
        if (M <= Points[0].Magnitude)
            return Points[0].Opacity;
        for (int I = 1; I < Count; ++I)
        {
            const CTGradientOpacityPoint& A = Points[I - 1];
            const CTGradientOpacityPoint& B = Points[I];
            if (M <= B.Magnitude)
                return fmaf((M - A.Magnitude) / (B.Magnitude - A.Magnitude), B.Opacity - A.Opacity, A.Opacity);
        }
        return Points[Count - 1].Opacity;
    }

    static __global__ void ctgradientopacity_kernel(const float* G, int Count, int Stride,
        const __grid_constant__ CTGradientOpacitySettings Settings, const float* Curve, int PointCount, float* Output)
    {
        // Read the curve once per block. Even inactive threads participate in validation.
        __shared__ CTGradientOpacityPoint Points[CTGradientOpacitySettings::MaxPoints];
        int Invalid = 0;
        if (Curve)
        {
            const int T = threadIdx.x;
            if (T < PointCount)
            {
                const float M = Curve[2 * T], A = Curve[2 * T + 1];
                Points[T] = {M, A};
                Invalid = !(isfinite(M) && M >= 0.f && A >= 0.f && A <= 1.f &&
                    (T == 0 || M > Curve[2 * T - 2]));
            }
            Invalid = __syncthreads_or(Invalid);
        }
        const int I = blockIdx.x * blockDim.x + threadIdx.x;
        if (I >= Count)
            return;
        if (Invalid || ctgradientopacity_invalid_input(G))
        {
            Output[I] = ctgradientopacity_invalid_value();
            return;
        }
        const float3 Gradient = make_float3(G[I], G[I + Stride], G[I + 2 * Stride]);
        Output[I] = ctgradientopacity_evaluate(Curve ? Points : Settings.GradientOpacity, PointCount, Gradient);
    }

    int ctgradientopacity_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CTGradientOpacitySettings& settings,
        const float* curve, int point_count, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = input_blob.w * input_blob.h * input_blob.d;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        ctgradientopacity_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data),
            count, static_cast<int>(input_blob.cstep), settings, curve, point_count,
            static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTGradientOpacity forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
