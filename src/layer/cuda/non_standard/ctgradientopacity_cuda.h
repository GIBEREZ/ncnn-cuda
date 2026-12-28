// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTGRADIENTOPACITY_CUDA_H
#define NCNN_CTGRADIENTOPACITY_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    struct CTGradientOpacityPoint
    {
        float Magnitude; // HU/mm
        float Opacity;
    };

    // Shade and Jitter control the corresponding operations during ray casting.
    struct CTGradientOpacitySettings
    {
        bool Shade = false;
        bool Jitter = false;
        unsigned int Seed = 0;

        // Magnitudes increase strictly. An empty curve leaves opacity unchanged.
        static constexpr int MaxPoints = 16;
        int GradientOpacityCount = 0;
        CTGradientOpacityPoint GradientOpacity[MaxPoints]{};

        float Ambient = 0.2f;
        float Diffuse = 0.7f;
        float Specular = 0.1f;
        float SpecularPower = 16.f;
        // A zero direction selects a headlight at the camera.
        float LightDirection[3]{};
    };

    int ctgradientopacity_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CTGradientOpacitySettings& settings,
        const float* curve, int point_count, CudaCompute& cmd, const Option& opt);

    class CTGradientOpacity_cuda : public Layer
    {
    public:
        CTGradientOpacity_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTGradientOpacitySettings lighting{};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTGRADIENTOPACITY_CUDA_H
