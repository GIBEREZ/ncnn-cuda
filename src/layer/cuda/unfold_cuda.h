// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_UNFOLD_CUDA_H
#define NCNN_UNFOLD_CUDA_H

#include "unfold.h"

#if NCNN_CUDA

namespace ncnn {

    int unfold_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Unfold& layer,
                    int outw, int left, int top, unsigned short pad_value16, CudaCompute& cmd, const Option& opt);

    class Unfold_cuda : public Unfold
    {
    public:
        Unfold_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_UNFOLD_CUDA_H
