// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_POWER_CUDA_H
#define NCNN_POWER_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int power_cuda(const CudaMat& input_blob, CudaMat& output_blob, float power, float scale, float shift, CudaCompute& cmd, const Option& opt);

    class Power_cuda : public Layer
    {
    public:
        Power_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        float power;
        float scale;
        float shift;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_POWER_CUDA_H
