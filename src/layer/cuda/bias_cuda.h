// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_BIAS_CUDA_H
#define NCNN_BIAS_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int bias_cuda_inplace(CudaMat& input_blob, const CudaMat& bias_blob, CudaCompute& cmd, const Option& opt);

    class Bias_cuda : public Layer
    {
    public:
        Bias_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        int bias_data_size;
        Mat bias_data;
        CudaMat bias_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_BIAS_CUDA_H
