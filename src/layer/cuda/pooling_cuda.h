// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_POOLING_CUDA_H
#define NCNN_POOLING_CUDA_H

#include "pooling.h"

#if NCNN_CUDA
namespace ncnn {

    struct PoolingCudaPadding
    {
        int left;
        int right;
        int top;
        int bottom;
        int wtail;
        int htail;
    };

    int pooling_cuda(const Pooling& layer, const CudaMat& input_blob, CudaMat& output_blob, const PoolingCudaPadding& padding, CudaCompute& cmd, const Option& opt);

    class Pooling_cuda : public Pooling
    {
    public:
        Pooling_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_POOLING_CUDA_H
