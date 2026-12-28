// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTMULTIVOLUME_CUDA_H
#define NCNN_CTMULTIVOLUME_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTMultiVolumeVector
    {
        float X, Y, Z;
    };

    struct CTMultiVolumeClipPlane
    {
        // Keep points satisfying dot(Normal, Pmm) >= OffsetMm.
        CTMultiVolumeVector Normal{0.f, 0.f, 1.f};
        float OffsetMm = 0.f;
    };

    struct CTMultiVolumeSpatialSettings
    {
        // Use trilinear sampling for intensities and nearest sampling for labels.
        bool Nearest = false;
        float FillHU = -1000.f;

        // Intersect additional planes with the normalized clipping box.
        int PlaneCount = 0;
        CTMultiVolumeClipPlane Planes[6]{};

        // Output voxel (i,j,k) maps to the following point in input millimeters.
        // OriginMm + i*AxisXmm + j*AxisYmm + k*AxisZmm includes the output spacing.
        int Width = 0, Height = 0, Depth = 0;
        CTMultiVolumeVector OriginMm{};
        CTMultiVolumeVector AxisXmm{1.f, 0.f, 0.f};
        CTMultiVolumeVector AxisYmm{0.f, 1.f, 0.f};
        CTMultiVolumeVector AxisZmm{0.f, 0.f, 1.f};
    };

    struct CTMultiVolumeGradientOpacityPoint
    {
        float Magnitude; // HU/mm
        float Opacity;
    };

    // Shade and Jitter control the corresponding operations during ray casting.
    struct CTMultiVolumeLightingSettings
    {
        bool Shade = false;
        bool Jitter = false;
        unsigned int Seed = 0;

        // Magnitudes increase strictly. An empty curve leaves opacity unchanged.
        static constexpr int MaxPoints = 16;
        int GradientOpacityCount = 0;
        CTMultiVolumeGradientOpacityPoint GradientOpacity[MaxPoints]{};

        float Ambient = 0.2f;
        float Diffuse = 0.7f;
        float Specular = 0.1f;
        float SpecularPower = 16.f;
        // A zero direction selects a headlight at the camera.
        float LightDirection[3]{};
    };

    enum class CTMultiVolumeQuality { Normal, Adaptive, Maximum };

    struct CTMultiVolumeSamplingSettings
    {
        CTMultiVolumeQuality Quality = CTMultiVolumeQuality::Normal;
        bool Interacting = false;
        float TargetFPS = 30.f;
        // Use the preceding frame for feedback during interaction only.
        float LastFrameMs = 0.f;
        float LastStepMm = 0.f;
        float MaxStepScale = 4.f;
    };

    struct CTMultiVolumeGrid
    {
        const float* Data;
        int W, H, D;
        CTMultiVolumeVector InverseSpacing;
    };

    struct CTMultiVolumeInput
    {
        CTMultiVolumeGrid Grid;
        const float* Table;
        int Last;
        float MinHU, MaxHU, InvRange;
    };

    // Each forward call copies the static settings before applying per-frame overrides.
    struct CTMultiVolumeSettings
    {
        int Width = 0, Height = 0;
        float StepMm = 0.5f;
        CTMultiVolumeVector SpacingMm{1.f, 1.f, 1.f};
        float MinHU = -1024.f, MaxHU = 3071.f;
        CTMultiVolumeVector EyeMm{0.f, 0.f, -1.f};
        CTMultiVolumeVector ForwardMm{0.f, 0.f, 1.f};
        CTMultiVolumeVector SpanXmm{1.f, 0.f, 0.f};
        CTMultiVolumeVector SpanYmm{0.f, 1.f, 0.f};
        bool Orthographic = false;
        CTMultiVolumeVector ClipMin{0.f, 0.f, 0.f}, ClipMax{1.f, 1.f, 1.f};
        float OpacityReferenceMm = 1.f, StopOpacity = 0.995f;
        CTMultiVolumeSpatialSettings Spatial{};
        CTMultiVolumeLightingSettings Lighting{};
        CTMultiVolumeSamplingSettings Sampling{};
        float SecondMinHU = -1024.f, SecondMaxHU = 3071.f, SecondOpacityScale = 1.f;
    };

    struct CTMultiVolumeFrame
    {
        CTMultiVolumeSettings Settings;
        CTMultiVolumeVector MinMm, MaxMm;
        CTMultiVolumeInput Primary, Secondary;
        const float* Occupancy;
        const float* Params;
        int ParamCount;
        int SelectedSlice = -1;
        float Extraction = 0.f;
        float* Output;
        int Stride;
    };

    int ctmultivolume_cuda(const CTMultiVolumeFrame& frame, CudaCompute& cmd, const Option& opt);

    class CTMultiVolume_cuda : public Layer
    {
    public:
        CTMultiVolume_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTMultiVolumeSettings settings{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTMULTIVOLUME_CUDA_H
