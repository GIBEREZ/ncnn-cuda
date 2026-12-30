// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_FLIP_CUDA_H
#define NCNN_FLIP_CUDA_H

#include "flip.h"

#if NCNN_CUDA

namespace ncnn {

    int flip_cuda(const CudaMat& input_blob, CudaMat& output_blob, int mask, CudaCompute& cmd, const Option& opt);

    class Flip_cuda : public Flip
    {
    public:
        Flip_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_FLIP_CUDA_H
