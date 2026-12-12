// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_RELU_CUDA_H
#define NCNN_RELU_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int relu_cuda(const CudaMat& input_blob, CudaMat& output_blob, int number, float slope, const Option& opt);

    class ReLU_cuda : public Layer
    {
    public:
        ReLU_cuda();
        int load_param(const ParamDict& pd) override;
        int upload_model(const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;

        float slope;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_RELU_CUDA_H
