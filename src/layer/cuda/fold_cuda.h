// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_FOLD_CUDA_H
#define NCNN_FOLD_CUDA_H

#include "fold.h"

#if NCNN_CUDA
namespace ncnn {

    int fold_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Fold& params,
                  int columns_w, int columns_h, CudaCompute& cmd, const Option& opt);

    class Fold_cuda : public Fold
    {
    public:
        Fold_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_FOLD_CUDA_H
