// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// Mish CUDA header

#ifndef NCNN_MISH_CUDA_H
#define NCNN_MISH_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int mish_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);
    int mish_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt);

    class Mish_cuda : public Layer
    {
    public:
        Mish_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_MISH_CUDA_H
