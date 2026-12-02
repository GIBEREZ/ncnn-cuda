// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_POOLING_CUDA_H
#define NCNN_POOLING_CUDA_H

#include "pooling.h"

namespace ncnn {

class Pooling_cuda : public Pooling
{
public:
    Pooling_cuda();

    using Pooling::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;

private:
    int forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob) const;
};

} // namespace ncnn

#endif // NCNN_POOLING_CUDA_H
