// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    Convolution_cuda::Convolution_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        pad_value = 0.f;
        int8_scale_term = 0;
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
        int8_scale_term = pd.get(8, 0);
        one_blob_only = !dynamic_weight;
        support_fp16_storage = !int8_scale_term;
        support_bf16_storage = !int8_scale_term;
#if NCNN_INT8
        support_int8_storage = int8_scale_term != 0;
#else
        if (int8_scale_term)
            return -1;
#endif

        return 0;
    }

    int Convolution_cuda::load_model(const ModelBin& mb)
    {
        if (dynamic_weight)
        {
            return 0;
        }

        Mat host_weights = mb.load(weight_data_size, 0);
        CudaMat bias;
        if (host_weights.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution load_model failed to read weights");
            return -100;
        }
        if (bias_term)
        {
            Mat host_bias = mb.load(num_output, 1);
            // An externally backed model vector only guarantees its logical bytes.
            if (host_bias.dims == 1)
                host_bias.cstep = host_bias.w;
            bias = CudaMat(host_bias);
            if (bias.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed to upload bias");
                return -100;
            }
        }

#if NCNN_INT8
        CudaMat descales;
        float bottom_scale = 1.f;
        float top_scale = 1.f;
        if (int8_scale_term)
        {
            if (num_output <= 0 || kernel_w <= 0 || kernel_h <= 0 || weight_data_size <= 0 || weight_data_size % num_output || (weight_data_size / num_output) % kernel_w || (weight_data_size / num_output / kernel_w) % kernel_h)
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed: invalid INT8 weight shape");
                return -1;
            }
            Mat weight_scales = mb.load(num_output, 1);
            Mat bottom_scales = mb.load(1, 1);
            Mat top_scales;
            if (int8_scale_term > 100)
                top_scales = mb.load(1, 1);
            if (weight_scales.empty() || weight_scales.w != num_output || weight_scales.elemsize != 4u || bottom_scales.empty() || bottom_scales.elemsize != 4u || (int8_scale_term > 100 && (top_scales.empty() || top_scales.elemsize != 4u)))
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed: missing INT8 scales");
                return -100;
            }
            const int K = weight_data_size / num_output;
            const int kernel_area = kernel_w * kernel_h;
            if (host_weights.elemsize == 4u)
            {
                Mat quantized;
                Option quant_opt;
                quant_opt.num_threads = 1;
                quant_opt.use_packing_layout = false;
                Mat kernels = host_weights.reshape(kernel_area, K / kernel_area, num_output);
                if (kernels.empty())
                    return -100;
                quantize_to_int8(kernels, quantized, weight_scales, quant_opt);
                if (quantized.empty())
                {
                    NCNN_LOGE("  *  CUDA Convolution load_model failed: INT8 weight quantization failed");
                    return -100;
                }
                host_weights = quantized.reshape(weight_data_size);
            }
            if (host_weights.empty() || host_weights.elemsize != 1u)
                return -100;

            // cuBLAS needs aligned rows even for a three-channel image or odd kernel.
            if (K > INT_MAX - 15)
                return -100;
            const int aligned_k = (K + 15) / 16 * 16;
            if (K != aligned_k)
            {
                if (num_output > INT_MAX / aligned_k)
                    return -100;
                Mat padded(num_output * aligned_k, (size_t)1u);
                if (padded.empty())
                    return -100;
                memset(padded.data, 0, (size_t)num_output * aligned_k);
                for (int q = 0; q < num_output; q++)
                    memcpy((signed char*)padded + (size_t)q * aligned_k, (const signed char*)host_weights + (size_t)q * K, K);
                host_weights = padded;
            }
            bottom_scale = bottom_scales[0];
            if (int8_scale_term > 100)
                top_scale = top_scales[0];
            Mat factors(num_output);
            if (factors.empty())
                return -100;
            for (int q = 0; q < num_output; q++)
                factors[q] = weight_scales[q] == 0.f ? 0.f : 1.f / (bottom_scale * weight_scales[q]);
            descales = CudaMat(factors);
            if (descales.empty())
                return -100;
        }
#endif
        if (host_weights.dims == 1)
            host_weights.cstep = host_weights.w;
        CudaMat weights(host_weights);
        if (weights.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution load_model failed to upload weights");
            return -100;
        }
        if (!cublas_handle)
            cublas_handle = convolution_cuda_create_cublas_handle();
        if (!cublas_handle)
            return -1;
#if NCNN_INT8
        descale_blob = descales;
        input_scale = bottom_scale;
        output_scale = top_scale;
#endif
        weight_fp16.release();
        weight_bf16.release();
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
        NCNN_LOGE("  *  Running CUDA Convolution forward  out=%d kernel=%dx%d stride=%dx%d dilation=%dx%d pad=%d,%d,%d,%d pad_value=%g bias=%d activation=%d scale_term=%d",
                  num_output, kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, pad_left, pad_right, pad_top, pad_bottom, pad_value, bias_term, activation_type, int8_scale_term);
#endif
        int ret;
#if NCNN_INT8
        if (int8_scale_term)
            ret = convolution_cuda_int8(input_blob, output_blob, opt);
        else
#endif
            if (input_blob.elemsize == 2u)
            ret = convolution_cuda_16bit(input_blob, weight_blob, bias_blob, output_blob, opt);
        else
            ret = convolution_cuda(input_blob, output_blob, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  ret=%d", ret);
            return ret;
        }

        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  output is empty");
            return -100;
        }
#if !defined(NDEBUG)
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Convolution forward done");
#endif
        return 0;
    }

    int Convolution_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        output_blobs.resize(1);
        if (!dynamic_weight && input_blobs.size() == 1)
            return forward(input_blobs[0], output_blobs[0], opt);
#if !defined(NDEBUG)
        NCNN_LOGE("  *  Running CUDA Convolution forward  dynamic=%d stride=%dx%d dilation=%dx%d bias=%d activation=%d",
                  dynamic_weight, stride_w, stride_h, dilation_w, dilation_h, bias_term, activation_type);
#endif
        const int ret = convolution_cuda_dynamic(input_blobs, output_blobs[0], opt);
        if (ret)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  dynamic ret=%d", ret);
            return ret;
        }
        if (output_blobs[0].empty() || !output_blobs[0].gpu_data)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  output is empty");
            return -100;
        }
#if !defined(NDEBUG)
        const CudaMat& out = output_blobs[0];
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", out.w, out.h, out.d, out.c, out.dims);
        NCNN_LOGE("  *  CUDA Convolution forward done");
#endif
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
