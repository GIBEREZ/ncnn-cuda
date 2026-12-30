// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_POOLING1D_CUDA_H
#define NCNN_POOLING1D_CUDA_H

#include "pooling1d.h"

#if NCNN_CUDA

namespace ncnn {

    struct Pooling1DCudaWindow
    {
        int left;
        int padded_w;
    };

    int pooling1d_cuda(
        const Pooling1D& layer, const CudaMat& input_blob, const Pooling1DCudaWindow& window,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class Pooling1D_cuda : public Pooling1D
    {
    public:
        Pooling1D_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_POOLING1D_CUDA_H
