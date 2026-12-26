// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONVOLUTIONDEPTHWISE1D_CUDA_H
#define NCNN_CONVOLUTIONDEPTHWISE1D_CUDA_H

#include "convolutiondepthwise1d.h"

#if NCNN_CUDA

namespace ncnn {

    int convolutiondepthwise1d_cuda(
        const CudaMat& input_blob,
        const CudaMat& weight_blob,
        const CudaMat& bias_blob,
        int num_output,
        int kernel_w,
        int stride_w,
        int dilation_w,
        int pad_left,
        int pad_right,
        float pad_value,
        int bias_term,
        int group,
        int activation_type,
        const Mat& activation_params,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class ConvolutionDepthWise1D_cuda : public ConvolutionDepthWise1D
    {
    public:
        ConvolutionDepthWise1D_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using ConvolutionDepthWise1D::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat weight_blob;
        CudaMat bias_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CONVOLUTIONDEPTHWISE1D_CUDA_H
