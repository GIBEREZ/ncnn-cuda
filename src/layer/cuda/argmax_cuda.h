// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ARGMAX_CUDA_H
#define NCNN_ARGMAX_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int argmax_cuda(const CudaMat& input_blob, CudaMat& output_blob, int topk, int out_max_val, CudaCompute& cmd, const Option& opt);

    class ArgMax_cuda : public Layer
    {
    public:
        ArgMax_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        int out_max_val;
        int topk;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ARGMAX_CUDA_H
