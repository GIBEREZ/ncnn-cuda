// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTMINIP_CUDA_H
#define NCNN_CTMINIP_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTMinIPVector
    {
        float X, Y, Z;
    };

    struct CTMinIPClipPlane
    {
        // Keep points satisfying dot(Normal, Pmm) >= OffsetMm.
        CTMinIPVector Normal{0.f, 0.f, 1.f};
        float OffsetMm = 0.f;
    };

    struct CTMinIPSpatialSettings
    {
        // Use trilinear sampling for intensities and nearest sampling for labels.
        bool Nearest = false;
        float FillHU = -1000.f;

        // Intersect additional planes with the normalized clipping box.
        int PlaneCount = 0;
        CTMinIPClipPlane Planes[6]{};

        // Output voxel (i,j,k) maps to the following point in input millimeters.
        // OriginMm + i*AxisXmm + j*AxisYmm + k*AxisZmm includes the output spacing.
        int Width = 0, Height = 0, Depth = 0;
        CTMinIPVector OriginMm{};
        CTMinIPVector AxisXmm{1.f, 0.f, 0.f};
        CTMinIPVector AxisYmm{0.f, 1.f, 0.f};
        CTMinIPVector AxisZmm{0.f, 0.f, 1.f};
    };

    struct CTMinIPGradientOpacityPoint
    {
        float Magnitude; // HU/mm
        float Opacity;
    };

    // Shade and Jitter control the corresponding operations during ray casting.
    struct CTMinIPLightingSettings
    {
        bool Shade = false;
        bool Jitter = false;
        unsigned int Seed = 0;

        // Magnitudes increase strictly. An empty curve leaves opacity unchanged.
        static constexpr int MaxPoints = 16;
        int GradientOpacityCount = 0;
        CTMinIPGradientOpacityPoint GradientOpacity[MaxPoints]{};

        float Ambient = 0.2f;
        float Diffuse = 0.7f;
        float Specular = 0.1f;
        float SpecularPower = 16.f;
        // A zero direction selects a headlight at the camera.
        float LightDirection[3]{};
    };

    enum class CTMinIPQuality { Normal, Adaptive, Maximum };

    struct CTMinIPSamplingSettings
    {
        CTMinIPQuality Quality = CTMinIPQuality::Normal;
        bool Interacting = false;
        float TargetFPS = 30.f;
        // Use the preceding frame for feedback during interaction only.
        float LastFrameMs = 0.f;
        float LastStepMm = 0.f;
        float MaxStepScale = 4.f;
    };

    struct CTMinIPGrid
    {
        const float* Data;
        int W, H, D;
        CTMinIPVector InverseSpacing;
    };

    struct CTMinIPVolume
    {
        CTMinIPGrid Grid;
        const float* Table;
        int Last;
        float MinHU, MaxHU, InvRange;
    };

    // Each forward call copies the static settings before applying per-frame overrides.
    struct CTMinIPSettings
    {
        int Width = 0, Height = 0;
        float StepMm = 0.5f;
        CTMinIPVector SpacingMm{1.f, 1.f, 1.f};
        float MinHU = -1024.f, MaxHU = 3071.f;
        CTMinIPVector EyeMm{0.f, 0.f, -1.f};
        CTMinIPVector ForwardMm{0.f, 0.f, 1.f};
        CTMinIPVector SpanXmm{1.f, 0.f, 0.f};
        CTMinIPVector SpanYmm{0.f, 1.f, 0.f};
        bool Orthographic = false;
        CTMinIPVector ClipMin{0.f, 0.f, 0.f}, ClipMax{1.f, 1.f, 1.f};
        float OpacityReferenceMm = 1.f, StopOpacity = 0.995f;
        CTMinIPSpatialSettings Spatial{};
        CTMinIPLightingSettings Lighting{};
        CTMinIPSamplingSettings Sampling{};
        float SecondMinHU = -1024.f, SecondMaxHU = 3071.f, SecondOpacityScale = 1.f;
    };

    struct CTMinIPFrame
    {
        CTMinIPSettings Settings;
        CTMinIPVector MinMm, MaxMm;
        CTMinIPVolume Primary, Secondary;
        const float* Occupancy;
        const float* Params;
        int ParamCount;
        int SelectedSlice = -1;
        float Extraction = 0.f;
        float* Output;
        int Stride;
    };

    int ctminip_cuda(const CTMinIPFrame& frame, CudaCompute& cmd, const Option& opt);

    class CTMinIP_cuda : public Layer
    {
    public:
        CTMinIP_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTMinIPSettings settings{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTMINIP_CUDA_H
