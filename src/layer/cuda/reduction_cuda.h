// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_REDUCTION_CUDA_H
#define LAYER_REDUCTION_CUDA_H

#include "reduction.h"

namespace ncnn {

class Reduction_cuda : public Reduction
{
public:
    Reduction_cuda();

    using Reduction::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;

private:
    int forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob) const;

    mutable CudaMat partials_cuda;
};

} // namespace ncnn

#endif // LAYER_REDUCTION_CUDA_H
