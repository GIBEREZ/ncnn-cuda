// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SPLIT_CUDA_H
#define NCNN_SPLIT_CUDA_H

#include "split.h"

#if NCNN_CUDA

namespace ncnn {

    class Split_cuda : public Split
    {
    public:
        Split_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SPLIT_CUDA_H
