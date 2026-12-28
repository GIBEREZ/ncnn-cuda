// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTINTERPOLATION_CUDA_H
#define NCNN_CTINTERPOLATION_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTInterpolationVector
    {
        float X, Y, Z;
    };

    int ctinterpolation_cuda(const CudaMat& volume, const CudaMat& points, CudaMat& output_blob,
        CTInterpolationVector spacing, bool nearest, float fill_hu, const float* params, CudaCompute& cmd, const Option& opt);

    class CTInterpolation_cuda : public Layer
    {
    public:
        CTInterpolation_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTInterpolationVector spacing{1.f, 1.f, 1.f};
        float fill_hu = -1000.f;
        bool nearest = false;
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTINTERPOLATION_CUDA_H
