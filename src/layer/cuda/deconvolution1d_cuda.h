// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DECONVOLUTION1D_CUDA_H
#define NCNN_DECONVOLUTION1D_CUDA_H

#include "deconvolution1d.h"

#if NCNN_CUDA

#include <mutex>

namespace ncnn {

    int deconvolution1d_cuda_create_cublas_handle(void*& dst);
    void deconvolution1d_cuda_destroy_cublas_handle(void* handle);

    int deconvolution1d_cuda(
        const CudaMat& input_blob,
        const CudaMat& weight_data,
        const CudaMat& bias_data,
        int inch,
        int num_output,
        int kernel_w,
        int dilation_w,
        int stride_w,
        int pad_left,
        int pad_right,
        int output_pad_right,
        int output_w,
        int activation_type,
        float activation_param0,
        float activation_param1,
        bool dynamic_weight,
        void* cublas_handle,
        std::mutex& cublas_mutex,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class Deconvolution1D_cuda : public Deconvolution1D
    {
    public:
        Deconvolution1D_cuda();
        ~Deconvolution1D_cuda() override;

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Deconvolution1D::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat weight_blob;
        CudaMat bias_blob;
        mutable std::mutex cublas_mutex;
        void* cublas_handle;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DECONVOLUTION1D_CUDA_H
