// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SHRINK_CUDA_H
#define NCNN_SHRINK_CUDA_H

#include "shrink.h"

#if NCNN_CUDA

namespace ncnn {

    int shrink_cuda_inplace(CudaMat& input_blob, float bias, float lambd, CudaCompute& cmd, const Option& opt);

    class Shrink_cuda : public Shrink
    {
    public:
        Shrink_cuda();

        using Shrink::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SHRINK_CUDA_H
