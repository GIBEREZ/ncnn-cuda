// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SELU_CUDA_H
#define NCNN_SELU_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int selu_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float lambda, const Option& opt);
    int selu_cuda_inplace(CudaMat& input_blob, float alpha, float lambda, const Option& opt);

    class SELU_cuda : public Layer
    {
    public:
        SELU_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;

    public:
        float alpha;
        float lambda;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SELU_CUDA_H
