// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_INNERPRODUCT_CUDA_H
#define NCNN_INNERPRODUCT_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Native retains the model's FP32 or quantized INT8 storage.
    enum class InnerProductWeightStorage
    {
        Native,
        FP16,
        BF16
    };

    int innerproduct_cuda(const CudaMat& input, CudaMat& output, const CudaMat& weights, const CudaMat& bias,
                          InnerProductWeightStorage weight_storage, int num_input, int activation_type, float param0, float param1,
                          CudaCompute& cmd, const Option& opt);

#if NCNN_INT8
    int innerproduct_cuda_int8(const CudaMat& input, CudaMat& output, const CudaMat& weights, const CudaMat& bias,
                               const CudaMat& descales, int num_input, float input_scale, int activation_type, float param0, float param1, CudaCompute& cmd, const Option& opt);
#endif

    class InnerProduct_cuda : public Layer
    {
    public:
        InnerProduct_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        Mat weight_data;
        Mat bias_data;
        CudaMat weight_blob;
        InnerProductWeightStorage weight_storage = InnerProductWeightStorage::Native;
        CudaMat bias_blob;
#if NCNN_INT8
        Mat descale_data;
        CudaMat descale_blob;
        float input_scale;
        int int8_scale_term;
#endif
        int num_output;
        int bias_term;
        int weight_data_size;
        int activation_type;
        Mat activation_params;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_INNERPRODUCT_CUDA_H
