// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONVOLUTION_CUDA_H
#define NCNN_CONVOLUTION_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    void* convolution_cuda_create_cublas_handle();
    void convolution_cuda_destroy_cublas_handle(void* handle);

    class Convolution_cuda : public Layer
    {
    public:
        Convolution_cuda();
        ~Convolution_cuda() override;
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int create_pipeline(const Option& opt) override;
        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
        int convolution_cuda_16bit(const CudaMat& in, const CudaMat& weights, const CudaMat& bias, CudaMat& out, CudaCompute& cmd, const Option& opt) const;
        int convolution_cuda_dynamic(const std::vector<CudaMat>& input_blobs, CudaMat& output, CudaCompute& cmd, const Option& opt) const;
        int convolution_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

#if NCNN_INT8
        int convolution_cuda_int8(const CudaMat& input, CudaMat& output, CudaCompute& cmd, const Option& opt) const;
#endif

    public:
        CudaMat weight_blob;
        CudaMat bias_blob;
#if NCNN_INT8
        CudaMat descale_blob;
        float input_scale;
        float output_scale;
#endif
        int int8_scale_term;

        int num_output;
        int kernel_w;
        int kernel_h;
        int pad_left;
        int pad_right;
        int pad_top;
        int pad_bottom;
        float pad_value;
        int dilation_w;
        int dilation_h;
        int stride_w;
        int stride_h;
        int dynamic_weight;
        int weight_data_size;
        int bias_term;
        int activation_type;
        Mat activation_params;

        mutable CudaMat winograd_weight_blob;
        mutable CudaMat winograd43_weight_blob;
        mutable cudaEvent_t winograd_ready;
        mutable cudaEvent_t winograd43_ready;
        void* cublas_handle;
        mutable Mutex forward_mutex;

    private:
        enum Storage { Unprepared, WeightFP32, WeightFP16, WeightBF16, WeightINT8 };
        static Storage pipeline_storage(const Option& opt);
        int forward_prepared(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

        Mat host_weight_data;
        Mat host_bias_data;
#if NCNN_INT8
        Mat host_descale_data;
#endif
        Storage weight_storage;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CONVOLUTION_CUDA_H
