// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ABSVAL_CUDA_H
#define NCNN_ABSVAL_CUDA_H
#include "layer.h"

namespace ncnn {
void absval_cuda_inplace(CudaMat& input_blob);
    class AbsVal_cuda : public Layer
    {
        public:
        AbsVal_cuda();
        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;
    };
}

#endif //NCNN_ABSVAL_CUDA_H
