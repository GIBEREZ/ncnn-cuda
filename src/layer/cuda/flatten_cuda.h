// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_FLATTEN_CUDA_H
#define NCNN_FLATTEN_CUDA_H

#include "flatten.h"

#if NCNN_CUDA

namespace ncnn {

int flatten_cuda(const CudaMat& bottom_blob, CudaMat& top_blob);

class Flatten_cuda : public Flatten
{
public:
    Flatten_cuda();

    using Flatten::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
};

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_FLATTEN_CUDA_H
