// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_CONVOLUTIONDEPTHWISE_CUDA_H
#define LAYER_CONVOLUTIONDEPTHWISE_CUDA_H

#include "convolutiondepthwise.h"

namespace ncnn {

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
    int forward_cuda(
        const CudaMat& bottom_blob,
        const CudaMat& weight_blob,
        const CudaMat& bias_blob,
        int num_output,
        int kernel_w,
        int kernel_h,
        CudaMat& top_blob) const;

    int forward_dynamic(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs) const;

    CudaMat weight_blob;
    CudaMat bias_blob;
};

} // namespace ncnn

#endif // LAYER_CONVOLUTIONDEPTHWISE_CUDA_H
