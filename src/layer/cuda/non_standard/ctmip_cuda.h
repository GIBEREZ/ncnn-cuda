// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTMIP_CUDA_H
#define NCNN_CTMIP_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTMIPVector
    {
        float X, Y, Z;
    };

    struct CTMIPClipPlane
    {
        // Keep points satisfying dot(Normal, Pmm) >= OffsetMm.
        CTMIPVector Normal{0.f, 0.f, 1.f};
        float OffsetMm = 0.f;
    };

    struct CTMIPSpatialSettings
    {
        // Use trilinear sampling for intensities and nearest sampling for labels.
        bool Nearest = false;
        float FillHU = -1000.f;

        // Intersect additional planes with the normalized clipping box.
        int PlaneCount = 0;
        CTMIPClipPlane Planes[6]{};

        // Output voxel (i,j,k) maps to the following point in input millimeters.
        // OriginMm + i*AxisXmm + j*AxisYmm + k*AxisZmm includes the output spacing.
        int Width = 0, Height = 0, Depth = 0;
        CTMIPVector OriginMm{};
        CTMIPVector AxisXmm{1.f, 0.f, 0.f};
        CTMIPVector AxisYmm{0.f, 1.f, 0.f};
        CTMIPVector AxisZmm{0.f, 0.f, 1.f};
    };

    struct CTMIPGradientOpacityPoint
    {
        float Magnitude; // HU/mm
        float Opacity;
    };

    // Shade and Jitter control the corresponding operations during ray casting.
    struct CTMIPLightingSettings
    {
        bool Shade = false;
        bool Jitter = false;
        unsigned int Seed = 0;

        // Magnitudes increase strictly. An empty curve leaves opacity unchanged.
        static constexpr int MaxPoints = 16;
        int GradientOpacityCount = 0;
        CTMIPGradientOpacityPoint GradientOpacity[MaxPoints]{};

        float Ambient = 0.2f;
        float Diffuse = 0.7f;
        float Specular = 0.1f;
        float SpecularPower = 16.f;
        // A zero direction selects a headlight at the camera.
        float LightDirection[3]{};
    };

    enum class CTMIPQuality { Normal, Adaptive, Maximum };

    struct CTMIPSamplingSettings
    {
        CTMIPQuality Quality = CTMIPQuality::Normal;
        bool Interacting = false;
        float TargetFPS = 30.f;
        // Use the preceding frame for feedback during interaction only.
        float LastFrameMs = 0.f;
        float LastStepMm = 0.f;
        float MaxStepScale = 4.f;
    };

    struct CTMIPGrid
    {
        const float* Data;
        int W, H, D;
        CTMIPVector InverseSpacing;
    };

    struct CTMIPVolume
    {
        CTMIPGrid Grid;
        const float* Table;
        int Last;
        float MinHU, MaxHU, InvRange;
    };

    // Each forward call copies the static settings before applying per-frame overrides.
    struct CTMIPSettings
    {
        int Width = 0, Height = 0;
        float StepMm = 0.5f;
        CTMIPVector SpacingMm{1.f, 1.f, 1.f};
        float MinHU = -1024.f, MaxHU = 3071.f;
        CTMIPVector EyeMm{0.f, 0.f, -1.f};
        CTMIPVector ForwardMm{0.f, 0.f, 1.f};
        CTMIPVector SpanXmm{1.f, 0.f, 0.f};
        CTMIPVector SpanYmm{0.f, 1.f, 0.f};
        bool Orthographic = false;
        CTMIPVector ClipMin{0.f, 0.f, 0.f}, ClipMax{1.f, 1.f, 1.f};
        float OpacityReferenceMm = 1.f, StopOpacity = 0.995f;
        CTMIPSpatialSettings Spatial{};
        CTMIPLightingSettings Lighting{};
        CTMIPSamplingSettings Sampling{};
        float SecondMinHU = -1024.f, SecondMaxHU = 3071.f, SecondOpacityScale = 1.f;
    };

    struct CTMIPFrame
    {
        CTMIPSettings Settings;
        CTMIPVector MinMm, MaxMm;
        CTMIPVolume Primary, Secondary;
        const float* Occupancy;
        const float* Params;
        int ParamCount;
        int SelectedSlice = -1;
        float Extraction = 0.f;
        float* Output;
        int Stride;
    };

    int ctmip_cuda(const CTMIPFrame& frame, CudaCompute& cmd, const Option& opt);

    class CTMIP_cuda : public Layer
    {
    public:
        CTMIP_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTMIPSettings settings{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTMIP_CUDA_H
