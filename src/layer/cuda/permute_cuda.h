// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PERMUTE_CUDA_H
#define NCNN_PERMUTE_CUDA_H

#include "permute.h"

namespace ncnn {

class Permute_cuda : public Permute
{
public:
    Permute_cuda();

    using Permute::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;

private:
    int forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob) const;
};

} // namespace ncnn

#endif // NCNN_PERMUTE_CUDA_H
