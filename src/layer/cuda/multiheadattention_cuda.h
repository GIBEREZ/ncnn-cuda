// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MULTIHEADATTENTION_CUDA_H
#define NCNN_MULTIHEADATTENTION_CUDA_H

#include "multiheadattention.h"

#if NCNN_CUDA

#include <memory>

namespace ncnn {

    int multiheadattention_cuda_context(const std::vector<CudaMat>& projected, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);
    int multiheadattention_cuda_qkv(const CudaMat* const inputs[3], CudaMat* projected, const CudaMat* weights,
                                    const CudaMat* biases, float scale, CudaCompute& cmd, const Option& opt);
    int multiheadattention_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weight,
                                const CudaMat& bias, float scale, const CudaMat* past, CudaCompute& cmd, const Option& opt);

    class MultiHeadAttention_cuda : public MultiHeadAttention
    {
    public:
        MultiHeadAttention_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        std::unique_ptr<Layer> attention;
        CudaMat weights[4];
        CudaMat biases[4];
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_MULTIHEADATTENTION_CUDA_H
