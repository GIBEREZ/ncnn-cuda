// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DEFORMABLECONV2D_CUDA_H
#define NCNN_DEFORMABLECONV2D_CUDA_H

#include "deformableconv2d.h"

#if NCNN_CUDA

namespace ncnn {

    int deformableconv2d_cuda(
        const DeformableConv2D& layer, const CudaMat& input_blob, const CudaMat& offset, const CudaMat& mask,
        const CudaMat& weights, const CudaMat& bias,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class DeformableConv2D_cuda : public DeformableConv2D
    {
    public:
        DeformableConv2D_cuda();

        int load_model(const ModelBin& mb) override;
        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat weight_blob;
        CudaMat bias_blob;
        bool bf16_weights;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DEFORMABLECONV2D_CUDA_H
