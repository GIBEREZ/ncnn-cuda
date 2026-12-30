// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "innerproduct_cuda.h"

#if NCNN_CUDA

#include "innerproduct.h"

#include <math.h>
#include <string.h>

namespace ncnn {

    InnerProduct_cuda::InnerProduct_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int InnerProduct_cuda::load_param(const ParamDict& pd)
    {
        InnerProduct params;
        const int ret = params.load_param(pd);
        if (ret != 0)
            return ret;

        num_output = params.num_output;
        bias_term = params.bias_term;
        weight_data_size = params.weight_data_size;
#if NCNN_INT8
        int8_scale_term = params.int8_scale_term;
        support_int8_storage = params.support_int8_storage;
#endif
        activation_type = params.activation_type;
        activation_params = params.activation_params;
        return 0;
    }

    // ModelBin may return a borrowed view. Keep only the logical values
    // alive until upload, even when the original data goes out of scope.
    static Mat innerproduct_model_vector(const Mat& data, int count)
    {
        if (data.empty() || data.elempack != 1 || data.n != 1 || (size_t)data.w * data.h * data.d * data.c != (size_t)count)
            return Mat();

        Mat flat = data.reshape(count);
        if (flat.empty() || flat.refcount)
            return flat;

        Mat owned(count, flat.elemsize);
        if (!owned.empty())
            memcpy(owned.data, flat.data, (size_t)count * flat.elemsize);
        return owned;
    }

    int InnerProduct_cuda::load_model(const ModelBin& mb)
    {
        weight_blob.release();
        bias_blob.release();
        if (num_output <= 0 || weight_data_size <= 0 || weight_data_size % num_output != 0)
            return -1;

        Mat weights = innerproduct_model_vector(mb.load(weight_data_size, 0), weight_data_size);
        if (weights.empty())
            return -100;

        Mat bias;
        if (bias_term)
        {
            bias = innerproduct_model_vector(mb.load(num_output, 1), num_output);
            if (bias.empty())
                return -100;
        }

#if NCNN_INT8
        descale_blob.release();
        descale_data.release();
        float scale = 1.f;
        if (int8_scale_term)
        {
            const Mat scales = mb.load(num_output, 1);
            const Mat input_scales = mb.load(1, 1);
            if (scales.empty() || input_scales.empty() || scales.w != num_output || input_scales.w != 1
                || scales.elemsize != 4u || input_scales.elemsize != 4u)
                return -100;
            if (weights.elemsize == 4u)
            {
                // Match InnerProduct::load_model for models storing weights in FP32.
                const int num_input = weight_data_size / num_output;
                Option opt_q;
                opt_q.num_threads = 1;
                opt_q.use_packing_layout = false;
                Mat quantized;
                quantize_to_int8(weights.reshape(num_input, num_output), quantized, scales, opt_q);
                if (quantized.empty())
                    return -100;
                weights = quantized.reshape(weight_data_size);
            }
            if (weights.elemsize != 1u)
                return -1;

            scale = input_scales[0];
            Mat descales(num_output);
            if (descales.empty())
                return -100;
            for (int p = 0; p < num_output; p++)
                descales[p] = scales[p] == 0.f ? 0.f : 1.f / (scale * scales[p]);
            descale_data = descales;
        }
        input_scale = scale;
#endif
        weight_data = weights;
        bias_data = bias;
        return 0;
    }

    // Only pack if every FP32 weight survives a bit-exact round trip.
    // In particular, preserve signed zero and reject rounded FP32 values.
    static bool innerproduct_pack_weights(const Mat& weights, Mat& packed, bool bf16)
    {
        const float* src = weights;
        unsigned short* dst = packed;
        for (int i = 0; i < weights.w; i++)
        {
            const float value = src[i];
            unsigned short bits;
            if (bf16)
                bits = float32_to_bfloat16(value);
            else
            {
                // The scalar NCNN encoder flushes half subnormals. Restore
                // values originally loaded from FP16 in units of 2^-24.
                const float magnitude = fabsf(value);
                if (magnitude > 0.f && magnitude < 1.f / 16384.f)
                    bits = (value < 0.f ? 0x8000u : 0u) | (unsigned short)(magnitude * 16777216.f);
                else
                    bits = float32_to_float16(value);
            }
            const float decoded = bf16 ? bfloat16_to_float32(bits) : float16_to_float32(bits);
            if (memcmp(src + i, &decoded, sizeof(float)) != 0)
                return false;
            dst[i] = bits;
        }
        return true;
    }

    int InnerProduct_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        InnerProductWeightStorage storage = InnerProductWeightStorage::Native;
        Mat packed;
        if (!weight_data.empty() && weight_data.elemsize == 4u && (opt.use_fp16_storage || opt.use_bf16_storage))
        {
            packed.create(weight_data_size, (size_t)2u);
            if (packed.empty())
            {
                NCNN_LOGE("  *  CUDA InnerProduct upload_model failed  packed weight allocation failed");
                return -100;
            }
            if (innerproduct_pack_weights(weight_data, packed, opt.use_bf16_storage))
                storage = opt.use_bf16_storage ? InnerProductWeightStorage::BF16 : InnerProductWeightStorage::FP16;
            else
                packed.release();
        }

        // Disable automatic conversion for FP32 fallback weights, bias and
        // descales. The transfer owns the staging copy after record_upload.
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(packed.empty() ? weight_data : packed, weight_blob, opt_upload);
        if (weight_blob.empty())
        {
            NCNN_LOGE("  *  CUDA InnerProduct upload_model failed  weight_data upload failed");
            return -100;
        }
        weight_storage = storage;
        if (bias_term)
        {
            cmd.record_upload(bias_data, bias_blob, opt_upload);
            if (bias_blob.empty())
            {
                NCNN_LOGE("  *  CUDA InnerProduct upload_model failed  bias_data upload failed");
                return -100;
            }
        }
#if NCNN_INT8
        if (int8_scale_term)
        {
            cmd.record_upload(descale_data, descale_blob, opt_upload);
            if (descale_blob.empty())
            {
                NCNN_LOGE("  *  CUDA InnerProduct upload_model failed  descale_data upload failed");
                return -100;
            }
        }
#endif
        if (opt.lightmode)
        {
            weight_data.release();
            bias_data.release();
#if NCNN_INT8
            descale_data.release();
#endif
        }
        return 0;
    }

    int InnerProduct_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA InnerProduct forward  num_output=%d bias=%d activation=%d weight_bits=%d", num_output, bias_term, activation_type, (int)(weight_blob.elemsize * 8));
        if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  missing input, weights or bias");
            return -100;
        }
        const bool narrow = input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        const size_t weight_size = weight_storage == InnerProductWeightStorage::Native ? 4u : 2u;
        bool valid_type = weight_blob.elemsize == weight_size && (input_blob.elemsize == 4u || narrow);
#if NCNN_INT8
        const bool int8 = opt.use_int8_inference && weight_blob.elemsize == 1u && !descale_blob.empty();
        valid_type = valid_type || (int8 && (input_blob.elemsize == 4u || input_blob.elemsize == 1u || narrow));
#endif
        if (!valid_type || (bias_term && bias_blob.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  unsupported input/model precision");
            return -1;
        }
        if (num_output <= 0 || weight_data_size <= 0 || weight_data_size % num_output != 0)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  invalid weight dimensions");
            return -1;
        }

        const int num_input = weight_data_size / num_output;
        const bool matrix = input_blob.dims == 2 && input_blob.w == num_input;
        if (!matrix && (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.c != num_input)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  input size does not match weights");
            return -1;
        }
        const int rows = matrix ? input_blob.h : 1;
        // Quantized projections dequantize into FP32 for every activation storage type.
        const size_t output_elemsize = weight_blob.elemsize == 1u ? 4u : input_blob.elemsize;
        if (output_blob.empty() || output_blob.dims != (matrix ? 2 : 1) || output_blob.w != num_output
            || output_blob.h != rows || output_blob.elemsize != output_elemsize || output_blob.allocator != opt.blob_cudaallocator)
        {
            if (matrix)
                output_blob.create(num_output, rows, output_elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(num_output, output_elemsize, opt.blob_cudaallocator);
        }
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  output allocation failed");
            return -100;
        }

        const float param0 = activation_params.w > 0 ? activation_params[0] : 0.f;
        const float param1 = activation_params.w > 1 ? activation_params[1] : 0.f;
#if NCNN_INT8
        if (int8)
        {
            const int ret = innerproduct_cuda_int8(input_blob, output_blob, weight_blob, bias_blob, descale_blob, num_input,
                                                   input_scale, activation_type, param0, param1, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA InnerProduct forward failed  innerproduct_cuda_int8 returned %d", ret);
                return ret;
            }
        }
        else
#endif
        {
            const int ret = innerproduct_cuda(input_blob, output_blob, weight_blob, bias_blob, weight_storage,
                                               num_input, activation_type, param0, param1, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA InnerProduct forward failed  innerproduct_cuda returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA InnerProduct forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
