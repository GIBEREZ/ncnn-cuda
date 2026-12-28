// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTADAPTIVESAMPLING_CUDA_H
#define NCNN_CTADAPTIVESAMPLING_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    enum class CTAdaptiveSamplingQuality { Normal, Adaptive, Maximum };

    struct CTAdaptiveSamplingSettings
    {
        CTAdaptiveSamplingQuality Quality = CTAdaptiveSamplingQuality::Normal;
        bool Interacting = false;
        float TargetFPS = 30.f;
        // Use the preceding frame for feedback during interaction only.
        float LastFrameMs = 0.f;
        float LastStepMm = 0.f;
        float MaxStepScale = 4.f;
    };

    int ctadaptivesampling_cuda(CudaMat& output_blob, float base_step, const CTAdaptiveSamplingSettings& settings,
        const float* feedback, CudaCompute& cmd, const Option& opt);

    class CTAdaptiveSampling_cuda : public Layer
    {
    public:
        CTAdaptiveSampling_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        float step_mm = 0.5f;
        CTAdaptiveSamplingSettings sampling{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTADAPTIVESAMPLING_CUDA_H
