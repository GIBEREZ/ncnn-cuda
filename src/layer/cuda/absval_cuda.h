// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ABSVAL_CUDA_H
#define NCNN_ABSVAL_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int absval_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt);

    class AbsVal_cuda : public Layer
    {
    public:
        AbsVal_cuda();

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ABSVAL_CUDA_H
