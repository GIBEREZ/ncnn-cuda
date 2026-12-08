// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SWISH_CUDA_H
#define NCNN_SWISH_CUDA_H

#include "layer.h"

#if NCNN_CUDA
namespace ncnn {

    int swish_cuda(const CudaMat& input, CudaMat& output, const Option& opt);

    class Swish_cuda : public Layer
    {
    public:
        Swish_cuda();

        using Layer::forward;
        int forward(const CudaMat& input, CudaMat& output, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& blob, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_SWISH_CUDA_H
