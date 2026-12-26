// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SOFTMAX_CUDA_H
#define NCNN_SOFTMAX_CUDA_H

#include "layer.h"

namespace ncnn {

#if NCNN_CUDA

    int softmax_cuda(const CudaMat& input_blob, CudaMat& output_blob, int axis, CudaCompute& cmd, const Option& opt);
    int softmax_cuda_inplace(CudaMat& input_blob, int axis, CudaCompute& cmd, const Option& opt);

    class Softmax_cuda : public Layer
    {
    public:
        Softmax_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        int axis;
    };

#endif // NCNN_CUDA

} // namespace ncnn

#endif // NCNN_SOFTMAX_CUDA_H
