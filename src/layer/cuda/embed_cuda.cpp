// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "embed_cuda.h"

#if NCNN_CUDA

#include <float.h>

namespace ncnn {

    static int embed_error(const char* path, const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA Embed %s failed  %s", path, reason);
        return code;
    }

    Embed_cuda::Embed_cuda()
        : weight_scale(1.f), weights_bf16(false)
    {
        num_output = 0;
        input_dim = 0;
        bias_term = 0;
        weight_data_size = 0;
        quantize_term = 0;
        one_blob_only = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Embed_cuda::load_param(const ParamDict& pd)
    {
        weight_data.release();
        bias_data.release();
        descale_data.release();
        weights.release();
        bias.release();
        descales.release();
        support_cuda = false;
        support_int8_storage = false;
        support_fp16_storage = false;
        support_bf16_storage = false;
        weight_scale = 1.f;

        const int ret = Embed::load_param(pd);
        if (ret != 0)
            return ret;

        if (num_output <= 0 || input_dim <= 0 || (long long)num_output * input_dim != weight_data_size)
            return embed_error("load_param", "invalid embedding table dimensions");

        if (quantize_term == 0)
        {
            support_cuda = true;
            support_fp16_storage = true;
            support_bf16_storage = true;
            return 0;
        }

        if (quantize_term == 900)
        {
#if NCNN_WEIGHT_QUANT
            // Embed::load_param already validated complete 32-element blocks.
            support_cuda = true;
            support_int8_storage = true;
            return 0;
#else
            return embed_error("load_param", "weight quantization disabled at build time");
#endif
        }

#if NCNN_WEIGHT_QUANT
        if (quantize_term == 903 || quantize_term == 904 || quantize_term == 905)
        {
            // Q4_0, Q4_K and Q6_K embedding tables run on the CPU layer.
            NCNN_LOGE("  *  CUDA Embed load_param  quantize_term=%d falls back to CPU", quantize_term);
            return 0;
        }
#endif

        if (quantize_term && quantize_term < 400)
        {
#if NCNN_INT8
            support_cuda = true;
            support_int8_storage = true;
            return 0;
#else
            return embed_error("load_param", "INT8 disabled at build time");
#endif
        }

        // Any other base-supported format runs on the CPU layer.
        NCNN_LOGE("  *  CUDA Embed load_param  quantize_term=%d falls back to CPU", quantize_term);
        return 0;
    }

    static bool valid_model_data(const Mat& data, int count, size_t elemsize)
    {
        return !data.empty() && data.elempack == 1 && data.elemsize == elemsize
               && (data.dims == 1 || data.dims == 2) && (long long)data.w * data.h == count;
    }

    int Embed_cuda::load_model(const ModelBin& mb)
    {
        weight_data.release();
        bias_data.release();
        descale_data.release();
        weights.release();
        bias.release();
        descales.release();
        weight_scale = 1.f;
        weights_bf16 = false;
        if (!support_cuda)
            return Embed::load_model(mb);
        if (weight_data_size == 0)
            return embed_error("load_model", "missing valid parameters");

        const Mat table = mb.load(weight_data_size, quantize_term == 900 ? 3 : 0);
        if (!valid_model_data(table, weight_data_size, quantize_term ? 1u : sizeof(float)))
            return embed_error("load_model", "invalid embedding weights", -100);

        Mat offsets;
        if (bias_term)
        {
            offsets = mb.load(num_output, 1);
            if (!valid_model_data(offsets, num_output, sizeof(float)))
                return embed_error("load_model", "invalid FP32 bias", -100);
        }

#if NCNN_WEIGHT_QUANT
        if (quantize_term == 900)
        {
            // The model stores one little-endian FP16 multiplier per block.
            const int bytes = weight_data_size / 32 * 2;
            descale_data = mb.load(bytes, 3);
            if (!valid_model_data(descale_data, bytes, 1u))
                return embed_error("load_model", "invalid Q8_0 block multipliers", -100);
        }
#endif
#if NCNN_INT8
        if (quantize_term && quantize_term != 900)
        {
            const Mat scale = mb.load(1, 1);
            if (!valid_model_data(scale, 1, sizeof(float)) || !(scale[0] > 0.f && scale[0] <= FLT_MAX))
                return embed_error("load_model", "missing or invalid INT8 weight scale", -100);
            weight_scale = scale[0];
        }
#endif

        weight_data = table;
        bias_data = offsets;
        return 0;
    }

    int Embed_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (!support_cuda)
            return 0;
        // CudaTransfer converts only floating tables. INT8 remains byte-exact.
        cmd.record_upload(weight_data, weights, opt);
        weights_bf16 = !quantize_term && opt.use_bf16_storage;
        const size_t table_size = quantize_term ? 1u : (weights_bf16 || opt.use_fp16_storage ? 2u : sizeof(float));
        if (weights.empty() || weights.elemsize != table_size)
        {
            NCNN_LOGE("  *  CUDA Embed upload_model failed  weight_data upload failed");
            return -100;
        }
        if (bias_term)
        {
            Option opt_upload = opt;
            opt_upload.use_fp16_storage = false;
            opt_upload.use_bf16_storage = false;
            cmd.record_upload(bias_data, bias, opt_upload);
            if (bias.empty() || bias.elemsize != sizeof(float))
            {
                NCNN_LOGE("  *  CUDA Embed upload_model failed  bias_data upload failed");
                return -100;
            }
        }
#if NCNN_WEIGHT_QUANT
        if (quantize_term == 900)
        {
            cmd.record_upload(descale_data, descales, opt);
            if (descales.empty() || descales.elemsize != 1u)
                return embed_error("upload_model", "Q8_0 multiplier upload failed", -100);
        }
#endif
        if (opt.lightmode)
        {
            weight_data.release();
            bias_data.release();
            descale_data.release();
        }
        return 0;
    }

    int Embed_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Embed forward  num_output=%d input_dim=%d bias_term=%d quantize_term=%d", num_output, input_dim, bias_term, quantize_term);
        if (!support_cuda)
            return embed_error("forward", "layer is configured for CPU execution");
        if (input_blob.empty() || !input_blob.gpu_data)
            return embed_error("forward", "input_blob is empty", -100);
        if (input_blob.elemsize != sizeof(int) || input_blob.dims < 1 || input_blob.dims > 4
            || input_blob.w <= 0 || (size_t)input_blob.w > input_blob.alloc_bytes / sizeof(int))
            return embed_error("forward", "expected INT32 word indices");
        if (&input_blob == &output_blob)
            return embed_error("forward", "requires a separate output tensor");
        if (weights.empty() || (bias_term && bias.empty()) || (quantize_term == 900 && descales.empty()))
            return embed_error("forward", "model weights, bias or multipliers not loaded", -100);

        const size_t output_size = !quantize_term && (opt.use_bf16_storage || opt.use_fp16_storage) ? 2u : sizeof(float);
        if (!quantize_term && (weights.elemsize != output_size || weights_bf16 != opt.use_bf16_storage))
            return embed_error("forward", "table storage does not match the requested precision");

        // The CPU layer consumes exactly the first w INT32 word indices.
        output_blob.create(num_output, input_blob.w, output_size, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
            return embed_error("forward", "output allocation failed", -100);

        const int ret = embed_cuda(input_blob, output_blob, weights, bias, descales, input_dim, weight_scale, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Embed forward failed  embed_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Embed forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
