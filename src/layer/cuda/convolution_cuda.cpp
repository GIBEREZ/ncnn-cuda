// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution_cuda.h"

#if NCNN_CUDA

namespace ncnn {
    Convolution_cuda::Convolution_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
        pad_value = 0.f;
        cublas_handle = 0;
    }

    Convolution_cuda::~Convolution_cuda()
    {
        if (cublas_handle)
        {
            convolution_cuda_destroy_cublas_handle(cublas_handle);
            cublas_handle = 0;
        }
    }

    int Convolution_cuda::load_param(const ParamDict& pd)
    {
        num_output = pd.get(0, 0);
        kernel_w = pd.get(1, 0);
        kernel_h = pd.get(11, kernel_w);
        pad_left = pd.get(4, 0);
        pad_right = pd.get(15, pad_left);
        pad_top = pd.get(14, pad_left);
        pad_bottom = pd.get(16, pad_top);
        pad_value = pd.get(18, 0.f);
        dilation_w = pd.get(2, 1);
        dilation_h = pd.get(12, dilation_w);
        stride_w = pd.get(3, 1);
        stride_h = pd.get(13, stride_w);
        dynamic_weight = pd.get(19, 0);
        weight_data_size = pd.get(6, 0);
        bias_term = pd.get(5, 0);
        activation_type = pd.get(9, 0);
        activation_params = pd.get(10, Mat());
        one_blob_only = !dynamic_weight;

        return 0;
    }

    int Convolution_cuda::load_model(const ModelBin& mb)
    {
        if (dynamic_weight)
        {
            return 0;
        }

        CudaMat weights(mb.load(weight_data_size, 0));
        CudaMat bias;
        if (weights.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution load_model failed to upload weights");
            return -100;
        }
        if (bias_term)
        {
            bias = CudaMat(mb.load(num_output, 0));
            if (bias.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed to upload bias");
                return -100;
            }
        }

        if (!cublas_handle)
            cublas_handle = convolution_cuda_create_cublas_handle();
        if (!cublas_handle)
            return -1;
        weight_blob = weights;
        bias_blob = bias;
        winograd_weight_blob.release();
        winograd43_weight_blob.release();
        return 0;
    }

    int Convolution_cuda::upload_model(const Option& opt)
    {
        return 0;
    }

    int Convolution_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
#if !defined(NDEBUG)
        NCNN_LOGE("  *  Running CUDA Convolution forward  out=%d kernel=%dx%d stride=%dx%d dilation=%dx%d pad=%d,%d,%d,%d pad_value=%g bias=%d activation=%d",
                  num_output, kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, pad_left, pad_right, pad_top, pad_bottom, pad_value, bias_term, activation_type);
#endif
        const int ret = Convolution_cuda_forward(input_blob, output_blob, opt);
        if (ret != 0)
            return ret;

#if !defined(NDEBUG)
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Convolution forward done");
#endif
        return 0;
    }

    int Convolution_cuda::forward(const std::vector<CudaMat>& inputs, std::vector<CudaMat>& outputs, const Option& opt) const
    {
        outputs.resize(1);
        if (!dynamic_weight && inputs.size() == 1)
            return forward(inputs[0], outputs[0], opt);
#if !defined(NDEBUG)
        NCNN_LOGE("  *  Running CUDA Convolution forward  dynamic=%d stride=%dx%d dilation=%dx%d bias=%d activation=%d",
                  dynamic_weight, stride_w, stride_h, dilation_w, dilation_h, bias_term, activation_type);
#endif
        const int ret = forward_dynamic(inputs, outputs[0], opt);
        if (ret)
            return ret;
#if !defined(NDEBUG)
        const CudaMat& out = outputs[0];
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", out.w, out.h, out.d, out.c, out.dims);
        NCNN_LOGE("  *  CUDA Convolution forward done");
#endif
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
