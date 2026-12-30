// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_INPUT_CUDA_H
#define NCNN_INPUT_CUDA_H

#include "input.h"

#if NCNN_CUDA

namespace ncnn {

    class Input_cuda : public Input
    {
    public:
        Input_cuda();

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_INPUT_CUDA_H
