// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctadaptivesampling_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>

namespace ncnn {

    // Reserve a quiet NaN payload for invalid parameters in all output elements.
    // Downstream CT layers can check the first element without rejecting ordinary NaNs.
    static constexpr unsigned int CTAdaptiveSamplingParamErrorBits = 0x7fc04354u;

    static __device__ inline float ctadaptivesampling_invalid_value()
    {
        return __uint_as_float(CTAdaptiveSamplingParamErrorBits);
    }

    static __device__ inline bool ctadaptivesampling_valid_flag(float value)
    {
        return value == 0.f || value == 1.f;
    }

    static __device__ inline bool ctadaptivesampling_valid_sampling(float Step, const CTAdaptiveSamplingSettings& S)
    {
        return (S.Quality == CTAdaptiveSamplingQuality::Normal || S.Quality == CTAdaptiveSamplingQuality::Adaptive ||
                S.Quality == CTAdaptiveSamplingQuality::Maximum) &&
            Step > 0.f && isfinite(Step) && isfinite(1.f / Step) &&
            S.TargetFPS > 0.f && isfinite(S.TargetFPS) &&
            S.MaxStepScale >= 1.f && isfinite(S.MaxStepScale * Step) &&
            S.LastFrameMs >= 0.f && isfinite(S.LastFrameMs) &&
            S.LastStepMm >= 0.f && isfinite(S.LastStepMm);
    }

    // Smooth frame feedback with a square root and restore the base step when idle.
    static __device__ inline float ctadaptivesampling_sampling_step_mm(float Base, const CTAdaptiveSamplingSettings& S)
    {
        if (S.Quality == CTAdaptiveSamplingQuality::Maximum)
            return 0.5f * Base;
        if (S.Quality != CTAdaptiveSamplingQuality::Adaptive || !S.Interacting || S.LastFrameMs == 0.f)
            return Base;
        const float Previous = S.LastStepMm > 0.f ? S.LastStepMm : Base;
        const float Ratio = S.LastFrameMs * (S.TargetFPS / 1000.f);
        return fminf(Base * S.MaxStepScale, fmaxf(Base, Previous * sqrtf(Ratio)));
    }

    static __global__ void ctadaptivesampling_kernel(float BaseStep, CTAdaptiveSamplingSettings Settings,
        const float* Feedback, float* Out)
    {
        if (Feedback)
        {
            Settings.Interacting = Feedback[0] != 0.f;
            Settings.LastFrameMs = Feedback[1];
            Settings.LastStepMm = Feedback[2];
            if (!ctadaptivesampling_valid_flag(Feedback[0]) || !ctadaptivesampling_valid_sampling(BaseStep, Settings))
            {
                Out[0] = ctadaptivesampling_invalid_value();
                return;
            }
        }
        Out[0] = ctadaptivesampling_sampling_step_mm(BaseStep, Settings);
    }

    int ctadaptivesampling_cuda(CudaMat& output_blob, float base_step, const CTAdaptiveSamplingSettings& settings,
        const float* feedback, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int threads_per_block = 1;
        const int blocks_per_grid = 1;
        ctadaptivesampling_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(base_step, settings, feedback,
            static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTAdaptiveSampling forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
