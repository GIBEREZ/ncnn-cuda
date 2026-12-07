// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONVOLUTIONDEPTHWISE_CUDA_H
#define NCNN_CONVOLUTIONDEPTHWISE_CUDA_H

#include "convolutiondepthwise.h"

#if NCNN_CUDA

namespace ncnn {

    int convolutiondepthwise_cuda(const ConvolutionDepthWise& layer, const CudaMat& bottom_blob,
                                 const CudaMat& weights, const CudaMat& bias, const CudaMat& descales,
                                 CudaMat& top_blob, const Option& opt);

    class ConvolutionDepthWise_cuda : public ConvolutionDepthWise
    {
    public:
        ConvolutionDepthWise_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int upload_model(const Option& opt) override;

        using ConvolutionDepthWise::forward;
        int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

    private:
        CudaMat weight_blob;
        CudaMat bias_blob;
        CudaMat descale_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CONVOLUTIONDEPTHWISE_CUDA_H
