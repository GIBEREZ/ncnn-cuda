// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONVOLUTION3D_CUDA_H
#define NCNN_CONVOLUTION3D_CUDA_H

#include "convolution3d.h"

#if NCNN_CUDA

#include <mutex>

namespace ncnn {

    void* convolution3d_cuda_create_cublas_handle();
    void convolution3d_cuda_destroy_cublas_handle(void* handle);

    int convolution3d_cuda_pack_weights(const Mat& weights, Mat& packed, bool bf16);

    int convolution3d_cuda(
        const CudaMat& input_blob,
        const CudaMat& weight_blob,
        const CudaMat& bias_blob,
        void* cublas_handle,
        int num_output,
        int kernel_w,
        int kernel_h,
        int kernel_d,
        int dilation_w,
        int dilation_h,
        int dilation_d,
        int stride_w,
        int stride_h,
        int stride_d,
        int pad_left,
        int pad_right,
        int pad_top,
        int pad_bottom,
        int pad_front,
        int pad_behind,
        float pad_value,
        int bias_term,
        int activation_type,
        const Mat& activation_params,
        CudaMat& output_blob,
        CudaMat& weight_winograd_blob,
        cudaEvent_t& weight_ready,
        CudaCompute& cmd,
        const Option& opt);

    class Convolution3D_cuda : public Convolution3D
    {
    public:
        Convolution3D_cuda();
        ~Convolution3D_cuda() override;

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int create_pipeline(const Option& opt) override;
        using Convolution3D::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Convolution3D::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        enum Storage
        {
            Unprepared,
            WeightFP32,
            WeightFP16,
            WeightBF16
        };

        static Storage pipeline_storage(const Option& opt);
        int convolution3d_cuda_16bit(const CudaMat& in, CudaMat& out, CudaCompute& cmd, const Option& opt) const;

        Storage weight_storage;
        CudaMat weight_blob;
        CudaMat bias_blob;
        mutable CudaMat weight_winograd_blob;
        mutable cudaEvent_t weight_ready;
        mutable std::mutex submission_mutex;
        void* cublas_handle;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CONVOLUTION3D_CUDA_H
