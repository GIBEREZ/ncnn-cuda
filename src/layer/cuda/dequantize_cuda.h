// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DEQUANTIZE_CUDA_H
#define NCNN_DEQUANTIZE_CUDA_H

#include "dequantize.h"

#if NCNN_CUDA

namespace ncnn {

    int dequantize_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_blob, int scale_data_size, float scale_value, const CudaMat& bias_blob, int bias_data_size, float bias_value, CudaCompute& cmd, const Option& opt);

    class Dequantize_cuda : public Dequantize
    {
    public:
        Dequantize_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        CudaMat scale_data_gpu;
        CudaMat bias_data_gpu;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DEQUANTIZE_CUDA_H
