// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H
#define NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H

#include "deconvolutiondepthwise.h"

#if NCNN_CUDA

namespace ncnn {

    inline int deconvolutiondepthwise_cuda_error(int code, const char* reason)
    {
        NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward failed  %s", reason);
        return code;
    }

    int deconvolutiondepthwise_cuda(const DeconvolutionDepthWise& layer, const CudaMat& input_blob, const CudaMat& weight_blob,
                                    const CudaMat& bias_blob, CudaMat& output_blob, int crop_left, int crop_top, bool weight_bf16, CudaCompute& cmd, const Option& opt);

    class DeconvolutionDepthWise_cuda : public DeconvolutionDepthWise
    {
    public:
        DeconvolutionDepthWise_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using DeconvolutionDepthWise::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        enum Storage { Unprepared, WeightFP32, WeightFP16, WeightBF16 };
        static Storage pipeline_storage(const Option& opt);
        int run(const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

        Storage weight_storage;
        CudaMat weight_blob;
        CudaMat bias_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H
