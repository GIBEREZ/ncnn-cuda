// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SQUEEZE_CUDA_H
#define NCNN_SQUEEZE_CUDA_H

#include "squeeze.h"

#if NCNN_CUDA

namespace ncnn {

    int squeeze_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class Squeeze_cuda : public Squeeze
    {
    public:
        Squeeze_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SQUEEZE_CUDA_H
