// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_REDUCTION_CUDA_H
#define NCNN_REDUCTION_CUDA_H

#include "reduction.h"

#if NCNN_CUDA
namespace ncnn {

    class Reduction_cuda : public Reduction
    {
    public:
        Reduction_cuda();

        using Layer::forward;
        int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;

    private:
        int forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const;

    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_REDUCTION_CUDA_H
