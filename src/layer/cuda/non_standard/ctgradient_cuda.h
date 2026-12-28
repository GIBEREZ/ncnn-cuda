// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTGRADIENT_CUDA_H
#define NCNN_CTGRADIENT_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTGradientVector
    {
        float X, Y, Z;
    };

    int ctgradient_cuda(const CudaMat& input_blob, CudaMat& output_blob, CTGradientVector spacing,
        const float* params, CudaCompute& cmd, const Option& opt);

    class CTGradient_cuda : public Layer
    {
    public:
        CTGradient_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        CTGradientVector spacing{1.f, 1.f, 1.f};
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTGRADIENT_CUDA_H
