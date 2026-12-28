// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTRAYPICK_CUDA_H
#define NCNN_CTRAYPICK_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTRayPickVector
    {
        float X, Y, Z;
    };

    struct CTRayPickClipPlane
    {
        // Keep points satisfying dot(Normal, Pmm) >= OffsetMm.
        CTRayPickVector Normal{0.f, 0.f, 1.f};
        float OffsetMm = 0.f;
    };

    struct CTRayPickSpatialSettings
    {
        // Use trilinear sampling for intensities and nearest sampling for labels.
        bool Nearest = false;
        float FillHU = -1000.f;

        // Intersect additional planes with the normalized clipping box.
        int PlaneCount = 0;
        CTRayPickClipPlane Planes[6]{};

        // Output voxel (i,j,k) maps to the following point in input millimeters.
        // OriginMm + i*AxisXmm + j*AxisYmm + k*AxisZmm includes the output spacing.
        int Width = 0, Height = 0, Depth = 0;
        CTRayPickVector OriginMm{};
        CTRayPickVector AxisXmm{1.f, 0.f, 0.f};
        CTRayPickVector AxisYmm{0.f, 1.f, 0.f};
        CTRayPickVector AxisZmm{0.f, 0.f, 1.f};
    };

    struct CTRayPickGradientOpacityPoint
    {
        float Magnitude; // HU/mm
        float Opacity;
    };

    // Shade and Jitter control the corresponding operations during ray casting.
    struct CTRayPickLightingSettings
    {
        bool Shade = false;
        bool Jitter = false;
        unsigned int Seed = 0;

        // Magnitudes increase strictly. An empty curve leaves opacity unchanged.
        static constexpr int MaxPoints = 16;
        int GradientOpacityCount = 0;
        CTRayPickGradientOpacityPoint GradientOpacity[MaxPoints]{};

        float Ambient = 0.2f;
        float Diffuse = 0.7f;
        float Specular = 0.1f;
        float SpecularPower = 16.f;
        // A zero direction selects a headlight at the camera.
        float LightDirection[3]{};
    };

    enum class CTRayPickQuality { Normal, Adaptive, Maximum };

    struct CTRayPickSamplingSettings
    {
        CTRayPickQuality Quality = CTRayPickQuality::Normal;
        bool Interacting = false;
        float TargetFPS = 30.f;
        // Use the preceding frame for feedback during interaction only.
        float LastFrameMs = 0.f;
        float LastStepMm = 0.f;
        float MaxStepScale = 4.f;
    };

    struct CTRayPickGrid
    {
        const float* Data;
        int W, H, D;
        CTRayPickVector InverseSpacing;
    };

    struct CTRayPickVolume
    {
        CTRayPickGrid Grid;
        const float* Table;
        int Last;
        float MinHU, MaxHU, InvRange;
    };

    // Each forward call copies the static settings before applying per-frame overrides.
    struct CTRayPickSettings
    {
        int Width = 0, Height = 0;
        float StepMm = 0.5f;
        CTRayPickVector SpacingMm{1.f, 1.f, 1.f};
        float MinHU = -1024.f, MaxHU = 3071.f;
        CTRayPickVector EyeMm{0.f, 0.f, -1.f};
        CTRayPickVector ForwardMm{0.f, 0.f, 1.f};
        CTRayPickVector SpanXmm{1.f, 0.f, 0.f};
        CTRayPickVector SpanYmm{0.f, 1.f, 0.f};
        bool Orthographic = false;
        CTRayPickVector ClipMin{0.f, 0.f, 0.f}, ClipMax{1.f, 1.f, 1.f};
        float OpacityReferenceMm = 1.f, StopOpacity = 0.995f;
        CTRayPickSpatialSettings Spatial{};
        CTRayPickLightingSettings Lighting{};
        CTRayPickSamplingSettings Sampling{};
        float SecondMinHU = -1024.f, SecondMaxHU = 3071.f, SecondOpacityScale = 1.f;
    };

    struct CTRayPickFrame
    {
        CTRayPickSettings Settings;
        CTRayPickVector MinMm, MaxMm;
        CTRayPickVolume Primary, Secondary;
        const float* Occupancy;
        const float* Params;
        int ParamCount;
        int SelectedSlice = -1;
        float Extraction = 0.f;
        float* Output;
        int Stride;
    };

    int ctraypick_cuda(const CTRayPickFrame& frame, const float* ray, CudaCompute& cmd, const Option& opt);

    class CTRayPick_cuda : public Layer
    {
    public:
        CTRayPick_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTRayPickVector spacing{1.f, 1.f, 1.f};
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTRAYPICK_CUDA_H
