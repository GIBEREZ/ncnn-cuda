// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "embed_cuda.h"

#if NCNN_CUDA

#include "embed.h"
#include <float.h>

namespace ncnn {

    static int embed_error(const char* path, const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA Embed %s failed  %s", path, reason);
        return code;
    }

    Embed_cuda::Embed_cuda()
        : num_output(0), input_dim(0), bias_term(0), weight_data_size(0), int8_scale_term(0), weight_scale(1.f)
    {
        one_blob_only = true;
        support_cuda = true;
    }

    int Embed_cuda::load_param(const ParamDict& pd)
    {
        weight_data.release();
        bias_data.release();
        weights.release();
        bias.release();
        weight_data_size = 0;
        support_int8_storage = false;

        Embed params;
        const int ret = params.load_param(pd);
        if (ret != 0)
            return ret;
        // Q8_0 has an untagged table and one FP16 multiplier per 32 weights.
        if (params.quantize_term == 900)
            return embed_error("load_param", "Q8_0 embedding weights are unsupported");
        if (params.num_output <= 0 || params.input_dim <= 0
            || (long long)params.num_output * params.input_dim != params.weight_data_size)
            return embed_error("load_param", "invalid embedding table dimensions");
#if NCNN_INT8
        support_int8_storage = params.int8_scale_term != 0;
#else
        if (params.int8_scale_term)
            return embed_error("load_param", "INT8 disabled at build time");
#endif
        num_output = params.num_output;
        input_dim = params.input_dim;
        bias_term = params.bias_term;
        weight_data_size = params.weight_data_size;
        int8_scale_term = params.int8_scale_term;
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
        weights.release();
        bias.release();
        weight_scale = 1.f;
        if (weight_data_size == 0)
            return embed_error("load_model", "missing valid parameters");

        const Mat table = mb.load(weight_data_size, 0);
        if (!valid_model_data(table, weight_data_size, int8_scale_term ? 1u : sizeof(float)))
            return embed_error("load_model", "invalid embedding weights", -100);

        Mat offsets;
        if (bias_term)
        {
            offsets = mb.load(num_output, 1);
            if (!valid_model_data(offsets, num_output, sizeof(float)))
                return embed_error("load_model", "invalid FP32 bias", -100);
        }

#if NCNN_INT8
        if (int8_scale_term)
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
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(weight_data, weights, opt_upload);
        if (weights.empty())
        {
            NCNN_LOGE("  *  CUDA Embed upload_model failed  weight_data upload failed");
            return -100;
        }
        if (bias_term)
        {
            cmd.record_upload(bias_data, bias, opt_upload);
            if (bias.empty())
            {
                NCNN_LOGE("  *  CUDA Embed upload_model failed  bias_data upload failed");
                return -100;
            }
        }
        if (opt.lightmode)
        {
            weight_data.release();
            bias_data.release();
        }
        return 0;
    }

    int Embed_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Embed forward  num_output=%d input_dim=%d bias_term=%d int8_scale_term=%d", num_output, input_dim, bias_term, int8_scale_term);
        if (input_blob.empty() || !input_blob.gpu_data)
            return embed_error("forward", "input_blob is empty", -100);
        if (input_blob.elemsize != sizeof(int) || input_blob.dims < 1 || input_blob.dims > 4
            || input_blob.w <= 0 || (size_t)input_blob.w > input_blob.alloc_bytes / sizeof(int))
            return embed_error("forward", "expected INT32 word indices");
        if (&input_blob == &output_blob)
            return embed_error("forward", "requires a separate output tensor");
        if (weights.empty() || (bias_term && bias.empty()))
            return embed_error("forward", "model weights or bias not loaded", -100);

        // Embed consumes the first w indices and always produces FP32, even with INT8 weights.
        if (output_blob.empty() || !output_blob.gpu_data || output_blob.gpu_data == input_blob.gpu_data
            || output_blob.dims != 2 || output_blob.w != num_output || output_blob.h != input_blob.w
            || output_blob.elemsize != sizeof(float) || output_blob.allocator != opt.blob_cudaallocator
            || !output_blob.refcount || NCNN_XADD(output_blob.refcount, 0) != 1
            || (size_t)num_output * input_blob.w > output_blob.alloc_bytes / sizeof(float))
        {
            output_blob.create(num_output, input_blob.w, sizeof(float), opt.blob_cudaallocator);
        }
        if (output_blob.empty() || !output_blob.gpu_data)
            return embed_error("forward", "output allocation failed", -100);

        const int ret = embed_cuda(input_blob, output_blob, weights, bias, input_dim, weight_scale, cmd, opt);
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
