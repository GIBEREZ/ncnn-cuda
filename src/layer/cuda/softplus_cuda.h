// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SOFTPLUS_CUDA_H
#define NCNN_SOFTPLUS_CUDA_H

#include "softplus.h"

#if NCNN_CUDA

namespace ncnn {

    int softplus_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt);

    class Softplus_cuda : public Softplus
    {
    public:
        Softplus_cuda();

        using Softplus::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SOFTPLUS_CUDA_H
