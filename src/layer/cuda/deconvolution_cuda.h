// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTION_CUDA_H
#define NCNN_DECONVOLUTION_CUDA_H

#include "deconvolution.h"

#if NCNN_CUDA
#include <mutex>

namespace ncnn {

    inline int deconvolution_cuda_error(int code, const char* reason)
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  %s", reason);
        return code;
    }

    void* deconvolution_cuda_create_cublas_handle();
    void deconvolution_cuda_destroy_cublas_handle(void* handle);

    class Deconvolution_cuda : public Deconvolution
    {
    public:
        Deconvolution_cuda();
        ~Deconvolution_cuda() override;

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int create_pipeline(const Option& opt) override;
        int upload_model(const Option& opt) override;

        using Deconvolution::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        enum Storage { Unprepared, WeightFP32, WeightFP16, WeightBF16 };
        static Storage pipeline_storage(const Option& opt);
        int prepare_model(Storage storage) const;
        int deconvolution_cuda(
            const CudaMat& input_blob,
            const CudaMat& weight_blob,
            const CudaMat& bias_blob,
            int inch,
            CudaMat& output_blob, const Option& opt) const;

        int deconvolution_cuda_dynamic(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const;

    private:
        mutable std::mutex weight_mutex;
        mutable Storage weight_storage;
        mutable CudaMat weight_blob;
        mutable CudaMat bias_blob;
        mutable CudaMat col_blob;
        void* cublas_handle;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_DECONVOLUTION_CUDA_H
