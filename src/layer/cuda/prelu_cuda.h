// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PRELU_CUDA_H
#define NCNN_PRELU_CUDA_H

#include "platform.h"

#if NCNN_CUDA
#include "prelu.h"

namespace ncnn {

    int prelu_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& slope_data, int num_slope, float slope_value, CudaCompute& cmd, const Option& opt);

    class PReLU_cuda : public PReLU
    {
    public:
        PReLU_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

        float slope_value;
        CudaMat slope_data_gpu;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_PRELU_CUDA_H
