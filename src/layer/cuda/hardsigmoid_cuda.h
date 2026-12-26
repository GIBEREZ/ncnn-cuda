// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_HARDSIGMOID_CUDA_H
#define NCNN_HARDSIGMOID_CUDA_H

#include "platform.h"

#if NCNN_CUDA
#include "hardsigmoid.h"

namespace ncnn {

    int hardsigmoid_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, float lower, float upper, CudaCompute& cmd, const Option& opt);

    class HardSigmoid_cuda : public HardSigmoid
    {
    public:
        HardSigmoid_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_HARDSIGMOID_CUDA_H
