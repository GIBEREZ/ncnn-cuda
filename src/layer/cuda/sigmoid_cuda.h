// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SIGMOID_CUDA_H
#define NCNN_SIGMOID_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int sigmoid_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);
    int sigmoid_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt);

    class Sigmoid_cuda : public Layer
    {
    public:
        Sigmoid_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SIGMOID_CUDA_H
