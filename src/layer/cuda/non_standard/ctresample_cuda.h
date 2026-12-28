// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTRESAMPLE_CUDA_H
#define NCNN_CTRESAMPLE_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTResampleVector
    {
        float X, Y, Z;
    };

    struct CTResampleClipPlane
    {
        // Keep points satisfying dot(Normal, Pmm) >= OffsetMm.
        CTResampleVector Normal{0.f, 0.f, 1.f};
        float OffsetMm = 0.f;
    };

    struct CTResampleSettings
    {
        // Use trilinear sampling for intensities and nearest sampling for labels.
        bool Nearest = false;
        float FillHU = -1000.f;

        // Intersect additional planes with the normalized clipping box.
        int PlaneCount = 0;
        CTResampleClipPlane Planes[6]{};

        // Output voxel (i,j,k) maps to the following point in input millimeters.
        // OriginMm + i*AxisXmm + j*AxisYmm + k*AxisZmm includes the output spacing.
        int Width = 0, Height = 0, Depth = 0;
        CTResampleVector OriginMm{};
        CTResampleVector AxisXmm{1.f, 0.f, 0.f};
        CTResampleVector AxisYmm{0.f, 1.f, 0.f};
        CTResampleVector AxisZmm{0.f, 0.f, 1.f};
    };

    int ctresample_cuda(const CudaMat& input_blob, CudaMat& output_blob, CTResampleVector spacing,
        const CTResampleSettings& spatial, const float* params, CudaCompute& cmd, const Option& opt);

    class CTResample_cuda : public Layer
    {
    public:
        CTResample_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTResampleVector spacing{1.f, 1.f, 1.f};
        CTResampleSettings spatial{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTRESAMPLE_CUDA_H
