// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_TANH_CUDA_H
#define NCNN_TANH_CUDA_H

#include "layer.h"

namespace ncnn {

class TanH_cuda : public Layer
{
public:
    TanH_cuda();

    using Layer::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;
};

} // namespace ncnn

#endif // NCNN_TANH_CUDA_H
