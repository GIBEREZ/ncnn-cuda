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

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(std::vector<CudaMat>& input_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_NOOP_CUDA_H
