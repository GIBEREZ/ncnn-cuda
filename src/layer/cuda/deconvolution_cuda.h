// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTION_CUDA_H
#define NCNN_DECONVOLUTION_CUDA_H

#include "deconvolution.h"

#if NCNN_CUDA

namespace ncnn {

    inline int deconvolution_cuda_error(int code, const char* reason)
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  %s", reason);
        return code;
    }

    class Deconvolution_cuda : public Deconvolution
    {
    public:
        Deconvolution_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Deconvolution::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        enum Storage { Unprepared, WeightFP32, WeightFP16, WeightBF16 };
        static Storage pipeline_storage(const Option& opt);
        int deconvolution_cuda(
            const CudaMat& input_blob,
            const CudaMat& weight_blob,
            const CudaMat& bias_blob,
            int inch,
            CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

        int deconvolution_cuda_dynamic(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const;

    private:
        Storage weight_storage;
        CudaMat weight_blob;
        CudaMat bias_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DECONVOLUTION_CUDA_H
