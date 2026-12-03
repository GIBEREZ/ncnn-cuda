// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H
#define NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H

#include "deconvolutiondepthwise.h"

namespace ncnn {

class DeconvolutionDepthWise_cuda : public DeconvolutionDepthWise
{
public:
    DeconvolutionDepthWise_cuda();

    int load_param(const ParamDict& pd) override;
    int load_model(const ModelBin& mb) override;
    int upload_model(const Option& opt) override;

    using DeconvolutionDepthWise::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

private:
    int forward_cuda(const CudaMat& bottom_blob, const CudaMat& weight_blob, const CudaMat& bias_blob, CudaMat& top_blob) const;
    int forward_dynamic(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs) const;

private:
    CudaMat weight_blob;
    CudaMat bias_blob;
};

} // namespace ncnn

#endif // NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H
