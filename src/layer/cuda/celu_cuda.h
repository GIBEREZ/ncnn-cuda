// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CELU_CUDA_H
#define NCNN_CELU_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int celu_cuda_inplace(CudaMat& input_blob, float alpha, CudaCompute& cmd, const Option& opt);

    class CELU_cuda : public Layer
    {
    public:
        CELU_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        float alpha;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CELU_CUDA_H
