// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_TANH_CUDA_H
#define NCNN_TANH_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int tanh_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt);

    class TanH_cuda : public Layer
    {
    public:
        TanH_cuda();

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_TANH_CUDA_H
