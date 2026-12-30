// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTIONDEPTHWISE1D_CUDA_H
#define NCNN_DECONVOLUTIONDEPTHWISE1D_CUDA_H

#include "deconvolutiondepthwise1d.h"

#if NCNN_CUDA

namespace ncnn {

    int deconvolutiondepthwise1d_cuda(
        const DeconvolutionDepthWise1D& layer, const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias, int left,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class DeconvolutionDepthWise1D_cuda : public DeconvolutionDepthWise1D
    {
    public:
        DeconvolutionDepthWise1D_cuda();

        int load_model(const ModelBin& mb) override;
        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat weight_blob;
        CudaMat bias_blob;
        bool bf16_weights;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DECONVOLUTIONDEPTHWISE1D_CUDA_H
