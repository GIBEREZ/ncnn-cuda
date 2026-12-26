// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PADDING_CUDA_H
#define NCNN_PADDING_CUDA_H

#include "padding.h"

#if NCNN_CUDA

namespace ncnn {

    int padding_cuda(const CudaMat& input_blob, CudaMat& output_blob, int left, int top, int front,
                     int type, float value, unsigned short value16, const void* per_channel_values, CudaCompute& cmd, const Option& opt);

    class Padding_cuda : public Padding
    {
    public:
        Padding_cuda();
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat per_channel_values;
        CudaMat per_channel_fp16;
        CudaMat per_channel_bf16;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_PADDING_CUDA_H
