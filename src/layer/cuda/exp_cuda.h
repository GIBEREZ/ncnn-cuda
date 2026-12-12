// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_EXP_CUDA_H
#define NCNN_EXP_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int exp_cuda(const CudaMat& input_blob, CudaMat& output_blob, float base, float scale, float shift);
    int exp_cuda_inplace(CudaMat& input_blob, float base, float scale, float shift);

    class Exp_cuda : public Layer
    {
    public:
        Exp_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;

    public:
        float base;
        float scale;
        float shift;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_EXP_CUDA_H
