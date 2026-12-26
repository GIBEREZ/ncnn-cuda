// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime_api.h>
#include <limits.h>
#include <math.h>
#include <string.h>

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
        winograd_ready = nullptr;
        winograd43_ready = nullptr;
        weight_storage = Unprepared;
    }

    Convolution_cuda::~Convolution_cuda()
    {
        if (winograd_ready)
        {
            const cudaError_t err = cudaEventDestroy(winograd_ready);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  cudaEventDestroy failed  %s", cudaGetErrorString(err));
            }
        }
        if (winograd43_ready)
        {
            const cudaError_t err = cudaEventDestroy(winograd43_ready);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  cudaEventDestroy failed  %s", cudaGetErrorString(err));
            }
        }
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
        weight_storage = Unprepared;
        host_weight_data.release();
        host_bias_data.release();
#if NCNN_INT8
        host_descale_data.release();
        descale_blob.release();
#endif
        weight_blob.release();
        bias_blob.release();
        winograd_weight_blob.release();
        winograd43_weight_blob.release();
        if (dynamic_weight)
            return 0;

        Mat host_weights = mb.load(weight_data_size, 0);
        if (host_weights.empty() || host_weights.dims != 1 || host_weights.w != weight_data_size ||
            host_weights.n != 1 || host_weights.elempack != 1 ||
            (!int8_scale_term && host_weights.elemsize != 2u && host_weights.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA Convolution load_model failed to read weights");
            return -100;
        }
        if (bias_term)
        {
            Mat host_bias = mb.load(num_output, 1);
            if (host_bias.empty() || host_bias.dims != 1 || host_bias.w != num_output ||
                host_bias.n != 1 || host_bias.elempack != 1 || host_bias.elemsize != 4u)
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed  invalid FP32 bias");
                return -100;
            }
            if (host_bias.refcount)
                host_bias_data = host_bias;
            else
            {
                host_bias_data.create(num_output);
                if (host_bias_data.empty())
                    return -100;
                memcpy(host_bias_data.data, host_bias.data, (size_t)num_output * sizeof(float));
            }
        }

#if NCNN_INT8
        float bottom_scale = 1.f;
        float top_scale = 1.f;
        if (int8_scale_term)
        {
            if (num_output <= 0 || kernel_w <= 0 || kernel_h <= 0 || weight_data_size <= 0 || weight_data_size % num_output || (weight_data_size / num_output) % kernel_w || (weight_data_size / num_output / kernel_w) % kernel_h)
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed  invalid INT8 weight shape");
                return -1;
            }
            Mat weight_scales = mb.load(num_output, 1);
            Mat bottom_scales = mb.load(1, 1);
            Mat top_scales;
            if (int8_scale_term > 100)
                top_scales = mb.load(1, 1);
            if (weight_scales.empty() || weight_scales.w != num_output || weight_scales.elemsize != 4u || bottom_scales.empty() || bottom_scales.elemsize != 4u || (int8_scale_term > 100 && (top_scales.empty() || top_scales.elemsize != 4u)))
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed  missing INT8 scales");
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
                    NCNN_LOGE("  *  CUDA Convolution load_model failed  INT8 weight quantization failed");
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
            host_descale_data = factors;
        }
#endif
        // Borrowed ModelBin buffers may not survive until upload_model.
        if (!host_weights.refcount)
        {
            host_weight_data.create(host_weights.w, host_weights.elemsize);
            if (host_weight_data.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution load_model failed  host weight allocation failed");
                return -100;
            }
            memcpy(host_weight_data.data, host_weights.data, (size_t)host_weights.w * host_weights.elemsize);
        }
        else
        {
            host_weight_data = host_weights;
        }
#if NCNN_INT8
        input_scale = bottom_scale;
        output_scale = top_scale;
#endif
        return 0;
    }

    Convolution_cuda::Storage Convolution_cuda::pipeline_storage(const Option& opt)
    {
        if (opt.use_bf16_storage)
            return WeightBF16;
        // Default Option enables FP16 even for an FP32 network. Match Gemm's
        // explicit pack1 selection before narrowing model weights.
        if (opt.use_fp16_storage && !opt.use_packing_layout && !opt.use_fp16_packed)
            return WeightFP16;
        return WeightFP32;
    }

    static unsigned short convolution_fp16_weight(float value)
    {
        // Preserve decoded FP16 subnormals that NCNN's scalar encoder flushes.
        const float magnitude = fabsf(value);
        if (magnitude > 0.f && magnitude < 1.f / 16384.f)
            return (value < 0.f ? 0x8000u : 0u) | (unsigned short)(magnitude * 16777216.f + 0.5f);
        return float32_to_float16(value);
    }

    int Convolution_cuda::create_pipeline(const Option&)
    {
        if (dynamic_weight || cublas_handle)
            return 0;
        cublas_handle = convolution_cuda_create_cublas_handle();
        if (!cublas_handle)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  cublasCreate failed");
            return -1;
        }
        return 0;
    }

    int Convolution_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (dynamic_weight)
            return 0;

        const Storage storage = int8_scale_term ? WeightINT8 : pipeline_storage(opt);
        if (weight_storage == storage && !weight_blob.empty())
            return 0;
        if (host_weight_data.empty() || (host_weight_data.elemsize == 2u && (storage == WeightFP32 || weight_storage != Unprepared)))
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  incompatible weight storage, reload the model");
            return -1;
        }

        Mat weights = host_weight_data;
        if (storage != WeightFP32 && weights.elemsize == 4u)
        {
            Mat packed(weight_data_size, (size_t)2u);
            if (packed.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  weight conversion allocation failed");
                return -100;
            }
            const float* src = host_weight_data;
            unsigned short* dst = packed;
            for (int i = 0; i < weight_data_size; i++)
                dst[i] = storage == WeightBF16 ? float32_to_bfloat16(src[i]) : convolution_fp16_weight(src[i]);
            weights = packed;
        }

        // The filters already have their final representation. Keep bias and descales in FP32.
        Option upload = opt;
        upload.use_fp16_storage = false;
        upload.use_bf16_storage = false;
        CudaMat uploaded_weights, uploaded_bias;
        cmd.record_upload(weights, uploaded_weights, upload);
        if (bias_term)
            cmd.record_upload(host_bias_data, uploaded_bias, upload);
#if NCNN_INT8
        CudaMat uploaded_descales;
        if (int8_scale_term)
        {
            cmd.record_upload(host_descale_data, uploaded_descales, upload);
            if (uploaded_descales.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  descale upload failed");
                return -100;
            }
        }
#endif
        if (uploaded_weights.empty() || (bias_term && uploaded_bias.empty()))
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  weight or bias upload failed");
            return -100;
        }
        winograd_weight_blob.release();
        winograd43_weight_blob.release();
        weight_blob = uploaded_weights;
        bias_blob = uploaded_bias;
#if NCNN_INT8
        descale_blob = uploaded_descales;
#endif
        weight_storage = storage;
        if (opt.lightmode)
        {
            host_weight_data.release();
            host_bias_data.release();
#if NCNN_INT8
            host_descale_data.release();
#endif
        }
        return 0;
    }

    int Convolution_cuda::forward_prepared(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        if (weight_storage == Unprepared || input_blob.empty() || &input_blob == &output_blob)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  missing weights, empty or aliased input");
            return -1;
        }
        if (weight_storage == WeightFP32 && input_blob.elemsize == 4u)
        {
            const int ret = convolution_cuda(input_blob, output_blob, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  convolution_cuda returned %d", ret);
            }
            return ret;
        }

        // A masked pipeline can have different options from Net::forward.
        // The prepared weight format must never be reinterpreted.
        const bool narrow = weight_storage != WeightFP32;
        if (input_blob.elemsize == 2u && ((!opt.use_bf16_storage && !opt.use_fp16_storage) ||
            (narrow && opt.use_bf16_storage != (weight_storage == WeightBF16))))
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  incompatible 16-bit input storage");
            return -1;
        }
        const int ret = convolution_cuda_16bit(input_blob, weight_blob, bias_blob, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  convolution_cuda_16bit returned %d", ret);
        }
        return ret;
    }

    int Convolution_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Convolution forward  out=%d kernel=%dx%d stride=%dx%d dilation=%dx%d pad=%d,%d,%d,%d pad_value=%g bias=%d activation=%d scale_term=%d",
                  num_output, kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, pad_left, pad_right, pad_top, pad_bottom, pad_value, bias_term, activation_type, int8_scale_term);
        int ret;
#if NCNN_INT8
        if (int8_scale_term)
        {
            ret = convolution_cuda_int8(input_blob, output_blob, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  convolution_cuda_int8 returned %d", ret);
            }
        }
        else
#endif
        {
            ret = forward_prepared(input_blob, output_blob, cmd, opt);
        }
        if (ret != 0)
            return ret;

        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  output is empty");
            return -100;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Convolution forward done");
        return 0;
    }

    int Convolution_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        output_blobs.resize(1);
        if (!dynamic_weight && input_blobs.size() == 1)
            return forward(input_blobs[0], output_blobs[0], cmd, opt);
        NCNN_LOGE("  *  Running CUDA Convolution forward  dynamic=%d stride=%dx%d dilation=%dx%d bias=%d activation=%d",
                  dynamic_weight, stride_w, stride_h, dilation_w, dilation_h, bias_term, activation_type);
        const int ret = convolution_cuda_dynamic(input_blobs, output_blobs[0], cmd, opt);
        if (ret)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  convolution_cuda_dynamic returned %d", ret);
            return ret;
        }
        if (output_blobs[0].empty() || !output_blobs[0].gpu_data)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  output is empty");
            return -100;
        }
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        NCNN_LOGE("  *  CUDA Convolution forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
