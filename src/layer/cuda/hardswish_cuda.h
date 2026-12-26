// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// HardSwish CUDA header

#ifndef NCNN_HARDSWISH_CUDA_H
#define NCNN_HARDSWISH_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int hardswish_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, CudaCompute& cmd, const Option& opt);
    int hardswish_cuda_inplace(CudaMat& input_blob, float alpha, float beta, CudaCompute& cmd, const Option& opt);

    class HardSwish_cuda : public Layer
    {
    public:
        HardSwish_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        float alpha;
        float beta;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_HARDSWISH_CUDA_H
