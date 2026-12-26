// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_REQUANTIZE_CUDA_H
#define NCNN_REQUANTIZE_CUDA_H

#include "platform.h"

#if NCNN_CUDA
#include "requantize.h"

namespace ncnn {

    int requantize_cuda(const CudaMat& input_blob, CudaMat& output_blob,
                        const CudaMat& scale_in_data, const CudaMat& scale_out_data, const CudaMat& bias_data,
                        int scale_in_data_size, int scale_out_data_size, int bias_data_size,
                        float scale_in_value, float scale_out_value, float bias_value,
                        int activation_type, float activation_param0, float activation_param1,
                        int segment_count, int segment_size, size_t input_stride, size_t output_stride, CudaCompute& cmd, const Option& opt);

    class Requantize_cuda : public Requantize
    {
    public:
        Requantize_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        float scale_in_value;
        float scale_out_value;
        float bias_value;
        float activation_param0;
        float activation_param1;

        CudaMat scale_in_data_gpu;
        CudaMat scale_out_data_gpu;
        CudaMat bias_data_gpu;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_REQUANTIZE_CUDA_H
