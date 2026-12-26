// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_BNLL_CUDA_H
#define NCNN_BNLL_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int bnll_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt);

    class BNLL_cuda : public Layer
    {
    public:
        BNLL_cuda();

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_BNLL_CUDA_H
