// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTPRESET_CUDA_H
#define NCNN_CTPRESET_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Display presets for the project demo.
    enum class CTPresetType { Bone, SoftTissue, Lung, Fat, Air };

    // Preset and custom tables apply visibility thresholds to the original HU.
    struct CTPresetTableDomain
    {
        int Size = 4096;
        float MinHU = -1024.f, MaxHU = 3071.f;
        float ShiftHU = 0.f, Stretch = 1.f, PivotHU = 0.f;
        float MinVisibleHU = -1024.f, MaxVisibleHU = 3071.f, OpacityScale = 1.f;
    };

    int ctpreset_cuda(CudaMat& output_blob, const CTPresetTableDomain& domain, CTPresetType preset,
        const float* params, CudaCompute& cmd, const Option& opt);

    class CTPreset_cuda : public Layer
    {
    public:
        CTPreset_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTPresetTableDomain domain{};
        CTPresetType preset = CTPresetType::Bone;
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTPRESET_CUDA_H
