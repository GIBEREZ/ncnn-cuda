// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_EMBED_CUDA_H
#define NCNN_EMBED_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int embed_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weights,
                   const CudaMat& bias, const CudaMat& descales, int input_dim, float weight_scale, CudaCompute& cmd, const Option& opt);

    class Embed_cuda : public Layer
    {
    public:
        Embed_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        int num_output;
        int input_dim;
        int bias_term;
        int weight_data_size;
        int quantize_term;
        float weight_scale;
        bool weights_bf16;
        Mat weight_data;
        Mat bias_data;
        Mat descale_data;
        CudaMat weights;
        CudaMat bias;
        CudaMat descales;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_EMBED_CUDA_H
