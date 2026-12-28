// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTTRANSFERFUNCTION_CUDA_H
#define NCNN_CTTRANSFERFUNCTION_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Midpoint and sharpness apply to the interval ending at the next point.
    struct CTTransferFunctionColorPoint
    {
        float HU;
        float R, G, B;
        float Midpoint = 0.5f;
        float Sharpness = 0.f;
    };

    struct CTTransferFunctionOpacityPoint
    {
        float HU;
        float Opacity;
        float Midpoint = 0.5f;
        float Sharpness = 0.f;
    };

    struct CTTransferFunctionCurves
    {
        // HU values increase strictly. Clamp outside the curve to its endpoints.
        static constexpr int MaxPoints = 16;
        int ColorCount = 2;
        int OpacityCount = 2;
        CTTransferFunctionColorPoint Colors[MaxPoints] = {{-1024, 0, 0, 0}, {3071, 1, 1, 1}};
        CTTransferFunctionOpacityPoint Opacities[MaxPoints] = {{-1024, 0}, {3071, 1}};
    };

    // Preset and custom tables apply visibility thresholds to the original HU.
    struct CTTransferFunctionTableDomain
    {
        int Size = 4096;
        float MinHU = -1024.f, MaxHU = 3071.f;
        float ShiftHU = 0.f, Stretch = 1.f, PivotHU = 0.f;
        float MinVisibleHU = -1024.f, MaxVisibleHU = 3071.f, OpacityScale = 1.f;
    };

    int cttransferfunction_cuda(CudaMat& output_blob, const CTTransferFunctionTableDomain& domain, const CTTransferFunctionCurves& settings,
        const float* params, bool replace_curves, CudaCompute& cmd, const Option& opt);

    class CTTransferFunction_cuda : public Layer
    {
    public:
        CTTransferFunction_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTTransferFunctionTableDomain domain{};
        CTTransferFunctionCurves curves{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTTRANSFERFUNCTION_CUDA_H
