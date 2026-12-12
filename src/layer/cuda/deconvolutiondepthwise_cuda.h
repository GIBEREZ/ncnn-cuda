// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H
#define NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H

#include "deconvolutiondepthwise.h"

#if NCNN_CUDA
#include <mutex>

namespace ncnn {

    inline int deconvolutiondepthwise_cuda_error(int code, const char* reason)
    {
#if NCNN_STDIO && defined(NDEBUG)
        fprintf(stderr, "  *  CUDA DeconvolutionDepthWise forward failed  %s\n", reason);
#else
        NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward failed  %s", reason);
#endif
        return code;
    }

    class DeconvolutionDepthWise_cuda : public DeconvolutionDepthWise
    {
    public:
        DeconvolutionDepthWise_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int upload_model(const Option& opt) override;

        using DeconvolutionDepthWise::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        int prepare_model16(bool bf16) const;
        int deconvolutiondepthwise_cuda(const CudaMat& input_blob, const CudaMat& weight_blob, const CudaMat& bias_blob, CudaMat& output_blob, const Option& opt) const;
        int deconvolutiondepthwise_cuda_dynamic(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const;

    private:
        mutable std::mutex weight_mutex;
        mutable CudaMat weight16[2];
        mutable CudaMat bias16[2];
        CudaMat weight_blob;
        CudaMat bias_blob;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_DECONVOLUTIONDEPTHWISE_CUDA_H
