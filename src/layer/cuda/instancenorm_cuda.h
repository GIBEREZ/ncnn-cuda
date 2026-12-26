// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_INSTANCENORM_CUDA_H
#define NCNN_INSTANCENORM_CUDA_H

#include "instancenorm.h"

#if NCNN_CUDA

namespace ncnn {

    class InstanceNorm_cuda : public InstanceNorm
    {
    public:
        InstanceNorm_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using InstanceNorm::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using InstanceNorm::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        int instancenorm_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

        CudaMat gamma_data_cuda;
        CudaMat beta_data_cuda;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_INSTANCENORM_CUDA_H
