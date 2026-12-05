// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_INNERPRODUCT_CUDA_H
#define NCNN_INNERPRODUCT_CUDA_H

#include "layer.h"

#if NCNN_CUDA
namespace ncnn {
    int innerproduct_cuda(const CudaMat& input, CudaMat& output, const CudaMat& weights, const CudaMat& bias,
                          int num_input, int activation_type, float param0, float param1);

    class InnerProduct_cuda : public Layer
    {
    public:
        InnerProduct_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

    private:
        CudaMat weight_blob;
        CudaMat bias_blob;
        int num_output;
        int bias_term;
        int weight_data_size;
        int activation_type;
        Mat activation_params;
    };
} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_INNERPRODUCT_CUDA_H
