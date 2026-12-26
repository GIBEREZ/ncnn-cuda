// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_BATCHNORM_CUDA_H
#define NCNN_BATCHNORM_CUDA_H

#if NCNN_CUDA

#include "batchnorm.h"

namespace ncnn {

    int batchnorm_cuda_inplace(CudaMat& input_blob, const CudaMat& a_data, const CudaMat& b_data, CudaCompute& cmd, const Option& opt);

    class BatchNorm_cuda : public BatchNorm
    {
    public:
        BatchNorm_cuda();
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat a_data_gpu;
        CudaMat b_data_gpu;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_BATCHNORM_CUDA_H
