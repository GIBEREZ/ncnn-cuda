// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTWINDOWING_CUDA_H
#define NCNN_CTWINDOWING_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int ctwindowing_cuda(const CudaMat& input_blob, CudaMat& output_blob, float width, float level,
        bool dicom_linear, const float* params, CudaCompute& cmd, const Option& opt);

    class CTWindowing_cuda : public Layer
    {
    public:
        CTWindowing_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        float window_width = 400.f;
        float window_level = 40.f;
        bool dicom_linear = false;
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTWINDOWING_CUDA_H
