// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTCLIPPING_CUDA_H
#define NCNN_CTCLIPPING_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTClippingVector
    {
        float X, Y, Z;
    };

    struct CTClippingPlane
    {
        // Keep points satisfying dot(Normal, Pmm) >= OffsetMm.
        CTClippingVector Normal{0.f, 0.f, 1.f};
        float OffsetMm = 0.f;
    };

    struct CTClippingSettings
    {
        // Use trilinear sampling for intensities and nearest sampling for labels.
        bool Nearest = false;
        float FillHU = -1000.f;

        // Intersect additional planes with the normalized clipping box.
        int PlaneCount = 0;
        CTClippingPlane Planes[6]{};

        // Output voxel (i,j,k) maps to the following point in input millimeters.
        // OriginMm + i*AxisXmm + j*AxisYmm + k*AxisZmm includes the output spacing.
        int Width = 0, Height = 0, Depth = 0;
        CTClippingVector OriginMm{};
        CTClippingVector AxisXmm{1.f, 0.f, 0.f};
        CTClippingVector AxisYmm{0.f, 1.f, 0.f};
        CTClippingVector AxisZmm{0.f, 0.f, 1.f};
    };

    int ctclipping_cuda(const CudaMat& input_blob, CudaMat& output_blob, CTClippingVector spacing,
        CTClippingVector lo, CTClippingVector hi, const CTClippingSettings& spatial,
        const float* params, int param_count, CudaCompute& cmd, const Option& opt);

    class CTClipping_cuda : public Layer
    {
    public:
        CTClipping_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTClippingVector spacing{1.f, 1.f, 1.f};
        CTClippingVector clip_min{};
        CTClippingVector clip_max{1.f, 1.f, 1.f};
        CTClippingSettings spatial{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTCLIPPING_CUDA_H
