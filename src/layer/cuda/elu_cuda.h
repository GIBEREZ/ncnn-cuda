// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ELU_CUDA_H
#define NCNN_ELU_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int elu_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, CudaCompute& cmd, const Option& opt);
    int elu_cuda_inplace(CudaMat& input_blob, float alpha, CudaCompute& cmd, const Option& opt);

    class ELU_cuda : public Layer
    {
    public:
        ELU_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        float alpha;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ELU_CUDA_H
