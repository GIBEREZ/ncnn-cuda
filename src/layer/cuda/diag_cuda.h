// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DIAG_CUDA_H
#define NCNN_DIAG_CUDA_H

#include "diag.h"

#if NCNN_CUDA

namespace ncnn {

    int diag_cuda(const CudaMat& input_blob, CudaMat& output_blob, int diagonal, CudaCompute& cmd, const Option& opt);

    class Diag_cuda : public Diag
    {
    public:
        Diag_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DIAG_CUDA_H
