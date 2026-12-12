// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_NOOP_CUDA_H
#define NCNN_NOOP_CUDA_H

#include "noop.h"

#if NCNN_CUDA

namespace ncnn {

    class Noop_cuda : public Noop
    {
    public:
        Noop_cuda();

        using Noop::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

        using Noop::forward_inplace;
        int forward_inplace(std::vector<CudaMat>& input_blobs, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_NOOP_CUDA_H
