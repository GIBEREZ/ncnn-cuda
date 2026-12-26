// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONVOLUTIONDEPTHWISE_CUDA_H
#define NCNN_CONVOLUTIONDEPTHWISE_CUDA_H

#include "convolutiondepthwise.h"

#if NCNN_CUDA

namespace ncnn {

    int convolutiondepthwise_prepare_weights16(const Mat& weights, Mat& packed, bool bf16);

    int convolutiondepthwise_cuda(const ConvolutionDepthWise& layer, const CudaMat& input_blob,
                                  const CudaMat& weights, const CudaMat& bias, const CudaMat& descales,
                                  CudaMat& output_blob, bool weight_bf16, CudaCompute& cmd, const Option& opt);

    class ConvolutionDepthWise_cuda : public ConvolutionDepthWise
    {
    public:
        ConvolutionDepthWise_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using ConvolutionDepthWise::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        enum Storage { Unprepared, WeightFP32, WeightFP16, WeightBF16 };
        static Storage pipeline_storage(const Option& opt);

        Storage weight_storage;
        CudaMat weight_blob;
        CudaMat bias_blob;
        Mat descale_data;
        CudaMat descale_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CONVOLUTIONDEPTHWISE_CUDA_H
