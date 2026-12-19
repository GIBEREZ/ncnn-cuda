// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MULTIHEADATTENTION_CUDA_H
#define NCNN_MULTIHEADATTENTION_CUDA_H

#include "multiheadattention.h"

#if NCNN_CUDA
#include <memory>

namespace ncnn {

    int multiheadattention_cuda_qkv(const CudaMat* const inputs[3], CudaMat* projected, const CudaMat* weights,
                                    const CudaMat* biases, float scale, bool bf16);
    int multiheadattention_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weight,
                                const CudaMat& bias, float scale, bool bf16, const CudaMat* past);

    class MultiHeadAttention_cuda : public MultiHeadAttention
    {
    public:
        MultiHeadAttention_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        std::unique_ptr<Layer> attention;
        CudaMat weights[4];
        CudaMat biases[4];
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_MULTIHEADATTENTION_CUDA_H
