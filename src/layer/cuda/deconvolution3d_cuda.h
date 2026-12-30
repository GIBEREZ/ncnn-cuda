// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTION3D_CUDA_H
#define NCNN_DECONVOLUTION3D_CUDA_H

#include "deconvolution3d.h"

#if NCNN_CUDA

namespace ncnn {

    int deconvolution3d_cuda(
        const Deconvolution3D& layer, const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias,
        int left, int top, int front,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class Deconvolution3D_cuda : public Deconvolution3D
    {
    public:
        Deconvolution3D_cuda();

        int load_model(const ModelBin& mb) override;
        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat weight_blob;
        CudaMat bias_blob;
        bool bf16_weights;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DECONVOLUTION3D_CUDA_H
