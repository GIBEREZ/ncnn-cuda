// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GELU_CUDA_H
#define NCNN_GELU_CUDA_H

#include "layer.h"

#if NCNN_CUDA
namespace ncnn {

    int gelu_cuda(const CudaMat& input_blob, CudaMat& output_blob, bool fast_gelu, CudaCompute& cmd, const Option& opt);

    class GELU_cuda : public Layer
    {
    public:
        GELU_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

        bool fast_gelu;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_GELU_CUDA_H
