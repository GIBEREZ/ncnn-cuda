// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTRESCALEHU_CUDA_H
#define NCNN_CTRESCALEHU_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int ctrescalehu_cuda(const CudaMat& input_blob, CudaMat& output_blob, float slope, float intercept, CudaCompute& cmd, const Option& opt);

    class CTRescaleHU_cuda : public Layer
    {
    public:
        CTRescaleHU_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        float slope = 0.f;
        float intercept = 0.f;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTRESCALEHU_CUDA_H
