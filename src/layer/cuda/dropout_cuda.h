// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DROPOUT_CUDA_H
#define NCNN_DROPOUT_CUDA_H

#include "platform.h"

#if NCNN_CUDA

#include "layer.h"

namespace ncnn {

    int dropout_cuda(const CudaMat& input_blob, CudaMat& output_blob, float scale, CudaCompute& cmd, const Option& opt);
    int dropout_cuda_inplace(CudaMat& input_blob, float scale, CudaCompute& cmd, const Option& opt);

    class Dropout_cuda : public Layer
    {
    public:
        Dropout_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

        float scale;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DROPOUT_CUDA_H
