// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_QUANTIZE_CUDA_H
#define NCNN_QUANTIZE_CUDA_H

#include "platform.h"

#if NCNN_CUDA
#include "quantize.h"

namespace ncnn {

    int quantize_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_data, int scale_data_size, float scale_value, CudaCompute& cmd, const Option& opt);

    class Quantize_cuda : public Quantize
    {
    public:
        Quantize_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Quantize::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        CudaMat scale_data_gpu;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_QUANTIZE_CUDA_H
