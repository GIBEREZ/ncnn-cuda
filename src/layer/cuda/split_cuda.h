// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_SPLIT_CUDA_H
#define LAYER_SPLIT_CUDA_H

#include "split.h"

#if NCNN_CUDA

namespace ncnn {

class Split_cuda : public Split
{
public:
    Split_cuda();

    using Split::forward;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;
};

} // namespace ncnn

#endif // NCNN_CUDA

#endif // LAYER_SPLIT_CUDA_H
