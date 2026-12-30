// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MULTIHEADATTENTION_CUDA_H
#define NCNN_MULTIHEADATTENTION_CUDA_H

#include "multiheadattention.h"

#if NCNN_CUDA

namespace ncnn {

    struct MultiHeadAttentionCudaWeights
    {
        CudaMat weights[4];
        CudaMat biases[4];
        CudaMat scales[4];
        CudaMat input_scales[4];
        int bits = 0;
        int block_size = 0;
        bool has_input_scales = false;
    };

    int multiheadattention_cuda(const CudaMat* const inputs[3], const CudaMat* past, bool reuse,
                                std::vector<CudaMat>& projected, CudaMat& context, CudaMat& output_blob,
                                const MultiHeadAttentionCudaWeights& model, float scale, CudaCompute& cmd, const Option& opt);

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
        MultiHeadAttentionCudaWeights model;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_MULTIHEADATTENTION_CUDA_H
