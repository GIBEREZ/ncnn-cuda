// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "multiheadattention_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    MultiHeadAttention_cuda::MultiHeadAttention_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int MultiHeadAttention_cuda::load_param(const ParamDict& pd)
    {
        support_cuda = false;
        support_fp16_storage = false;
        support_bf16_storage = false;
        support_int8_storage = false;
        model = MultiHeadAttentionCudaWeights();
        const int heads = pd.get(1, 1);
        const int embed = pd.get(0, 0);
        if (heads <= 0 || embed <= 0 || embed % heads)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention load_param failed  invalid head count or embedding dimension");
            return -1;
        }

        const int ret = MultiHeadAttention::load_param(pd);
        if (ret)
            return ret;
        if (weight_data_size <= 0 || weight_data_size % embed_dim || kdim <= 0 || vdim <= 0
            || kdim > INT_MAX / embed_dim || vdim > INT_MAX / embed_dim)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention load_param failed  invalid projection dimensions");
            return -1;
        }
        if (weight_block_quantize)
        {
#if NCNN_WEIGHT_QUANT
            if (weight_dynamic_int8)
            {
                // Dynamic W4A8 activation quantization is not implemented on CUDA.
                NCNN_LOGE("  *  CUDA MultiHeadAttention load_param  quantize_term=%d falls back to CPU", quantize_term);
                support_cuda = false;
                support_fp16_storage = false;
                support_bf16_storage = false;
                support_int8_storage = false;
                return 0;
            }
            model.bits = weight_bits;
            model.block_size = weight_block_size;
            model.has_input_scales = weight_has_input_scale;
#else
            return -1;
#endif
        }
        else if (quantize_term)
            model.bits = 8;

        support_cuda = true;
        support_fp16_storage = !quantize_term;
        support_bf16_storage = !quantize_term;
        // The packed 4/6-bit formats also store their weight rows in byte buffers.
        support_int8_storage = quantize_term != 0;
        return 0;
    }

    static bool valid_tensor(const Mat& m, int count, size_t bytes)
    {
        return !m.empty() && m.elempack == 1 && m.elemsize == bytes && m.c == 1 && m.d == 1
               && (size_t)m.w * m.h == (size_t)count;
    }

    int MultiHeadAttention_cuda::load_model(const ModelBin& mb)
    {
        if (!support_cuda)
            return MultiHeadAttention::load_model(mb);
        for (int i = 0; i < 4; i++)
        {
            model.weights[i].release();
            model.biases[i].release();
            model.scales[i].release();
            model.input_scales[i].release();
        }

#if NCNN_INT8
        // Read the scalar separately so a truncated model cannot be indexed.
        if (quantize_term && !weight_block_quantize)
        {
            const int qdim = weight_data_size / embed_dim;
            Mat* weights[] = {&q_weight_data, &k_weight_data, &v_weight_data, &out_weight_data};
            Mat* biases[] = {&q_bias_data, &k_bias_data, &v_bias_data, &out_bias_data};
            const int widths[] = {qdim, kdim, vdim, embed_dim};
            for (int i = 0; i < 4; i++)
            {
                const int rows = i == 3 ? qdim : embed_dim;
                *weights[i] = mb.load(rows * widths[i], 0);
                *biases[i] = mb.load(rows, 1);
                if (weights[i]->empty() || biases[i]->empty())
                {
                    NCNN_LOGE("  *  CUDA MultiHeadAttention load_model failed  missing projection %d weights or bias", i);
                    return -100;
                }
            }
            q_weight_data_int8_scales = mb.load(embed_dim, 1);
            k_weight_data_int8_scales = mb.load(embed_dim, 1);
            v_weight_data_int8_scales = mb.load(embed_dim, 1);
            const Mat out_scale = mb.load(1, 1);
            if (!valid_tensor(out_scale, 1, 4u))
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention load_model failed  invalid output weight scale");
                return -100;
            }
            out_weight_data_int8_scale = out_scale[0];
            return 0;
        }
#endif
        return MultiHeadAttention::load_model(mb);
    }

    int MultiHeadAttention_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (!support_cuda)
            return 0;
        Option upload_opt = opt;
        upload_opt.use_fp16_storage = false;
        upload_opt.use_bf16_storage = false;
        const Mat* weights[] = {&q_weight_data, &k_weight_data, &v_weight_data, &out_weight_data};
        const Mat* biases[] = {&q_bias_data, &k_bias_data, &v_bias_data, &out_bias_data};
        const int qdim = weight_data_size / embed_dim;
        const int widths[] = {qdim, kdim, vdim, embed_dim};
        const Mat* scales[4] = {};
        const Mat* input_scales[4] = {};
#if NCNN_INT8
        Mat out_scale;
        if (quantize_term && !weight_block_quantize)
        {
            out_scale.create(1);
            if (out_scale.empty())
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention upload_model failed  scale allocation failed");
                return -100;
            }
            out_scale[0] = out_weight_data_int8_scale;
            scales[0] = &q_weight_data_int8_scales;
            scales[1] = &k_weight_data_int8_scales;
            scales[2] = &v_weight_data_int8_scales;
            scales[3] = &out_scale;
        }
#endif
#if NCNN_WEIGHT_QUANT
        if (weight_block_quantize)
        {
            scales[0] = &q_weight_data_quantize_scales;
            scales[1] = &k_weight_data_quantize_scales;
            scales[2] = &v_weight_data_quantize_scales;
            scales[3] = &out_weight_data_quantize_scales;
            input_scales[0] = &q_weight_data_input_scales;
            input_scales[1] = &k_weight_data_input_scales;
            input_scales[2] = &v_weight_data_input_scales;
            input_scales[3] = &out_weight_data_input_scales;
        }
#endif
        for (int i = 0; i < 4; i++)
        {
            const int rows = i == 3 ? qdim : embed_dim;
            const int width = widths[i];
            const int stride = model.bits ? (int)(((size_t)width * model.bits + 7) / 8) : width;
            const int scale_count = model.block_size ? (1 + (width - 1) / model.block_size) * rows : i == 3 ? 1 : rows;
            if (!valid_tensor(*weights[i], stride * rows, model.bits ? 1u : 4u) || !valid_tensor(*biases[i], rows, 4u)
                || (model.bits && (!scales[i] || !valid_tensor(*scales[i], scale_count, 4u)))
                || (model.has_input_scales && (!input_scales[i] || !valid_tensor(*input_scales[i], width, 4u))))
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention upload_model failed  invalid projection %d weights, bias or scales", i);
                return -1;
            }
            cmd.record_upload(*weights[i], model.weights[i], upload_opt);
            cmd.record_upload(*biases[i], model.biases[i], upload_opt);
            if (model.bits)
                cmd.record_upload(*scales[i], model.scales[i], upload_opt);
            if (model.has_input_scales)
                cmd.record_upload(*input_scales[i], model.input_scales[i], upload_opt);
            if (model.weights[i].empty() || model.biases[i].empty() || (model.bits && model.scales[i].empty())
                || (model.has_input_scales && model.input_scales[i].empty()))
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention upload_model failed  projection %d upload failed", i);
                return -100;
            }
        }
        return 0;
    }

    int MultiHeadAttention_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA MultiHeadAttention forward  embed_dim=%d num_heads=%d scale=%g attn_mask=%d kv_cache=%d quantize_term=%d",
                  embed_dim, num_heads, scale, attn_mask, kv_cache, quantize_term);
        const int sources = (int)input_blobs.size() - (attn_mask ? 1 : 0) - (kv_cache ? 2 : 0);
        const int outputs = kv_cache ? 3 : 1;
        if (!support_cuda || sources < 1 || sources > 3 || (int)output_blobs.size() < outputs)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  unsupported model or invalid input/output count");
            return -1;
        }

        int q = 0, k = 0, v = 0, mask = 0, pk = 0, pv = 0;
        resolve_bottom_blob_index((int)input_blobs.size(), q, k, v, mask, pk, pv);
        const size_t bytes = input_blobs[q].elemsize;
        const int width = embed_dim / num_heads;
        const int qdim = weight_data_size / embed_dim;
        const bool narrow = !quantize_term && bytes == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        if (quantize_term && !weight_block_quantize && !opt.use_int8_inference)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  INT8 model requires INT8 inference");
            return -1;
        }
        if ((bytes != 4u && !narrow) || (kv_cache && input_blobs[pk].empty() != input_blobs[pv].empty()))
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  invalid storage or unpaired KV cache");
            return -1;
        }

        CudaAllocator* workspace = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        if (!workspace)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  command workspace allocator unavailable");
            return -100;
        }

        for (int i = 0; i < 4; i++)
        {
            if (model.weights[i].empty() || model.biases[i].empty() || (model.bits && model.scales[i].empty())
                || (model.has_input_scales && model.input_scales[i].empty()))
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  missing projection %d weights, bias or scales", i);
                return -100;
            }
        }

        const int past_len = kv_cache && !input_blobs[pk].empty() ? input_blobs[pk].h : 0;
        const bool reuse = past_len > 0 && q != k;
        const int indices[] = {q, k, v};
        const int widths[] = {qdim, kdim, vdim};
        const int caches[] = {0, pk, pv};
        std::vector<CudaMat> projected(attn_mask ? 4 : 3);
        for (int i = 0; i < 3; i++)
        {
            const CudaMat& src = input_blobs[indices[i]];
            const CudaMat* past = i && past_len ? &input_blobs[caches[i]] : 0;
            if (past && (past->dims != 3 || past->w != width || past->h != past_len || past->c != num_heads
                         || past->elemsize != bytes || !past->gpu_data))
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  invalid cache for projection %d", i);
                return -1;
            }
            if (past && reuse)
            {
                projected[i] = *past;
                continue;
            }
            if (src.empty() || !src.gpu_data || src.dims != 2 || src.elemsize != bytes || src.w != widths[i]
                || (i == 2 && src.h != input_blobs[k].h) || (past && src.h > INT_MAX - past_len))
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  invalid shape or storage for projection %d", i);
                return -1;
            }

            CudaAllocator* allocator = workspace;
            if (kv_cache && i)
                allocator = opt.kvcache_cudaallocator ? opt.kvcache_cudaallocator : opt.blob_cudaallocator;
            // Cache rows retain the activation type. Uncached projections stay in FP32.
            projected[i].create(width, src.h + (past ? past_len : 0), num_heads, kv_cache ? bytes : 4u, allocator);
            if (projected[i].empty() || !projected[i].gpu_data)
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  projection %d allocation failed", i);
                return -100;
            }
        }
        if (attn_mask)
        {
            const CudaMat& m = input_blobs[mask];
            if (m.empty() || m.dims < 2 || m.dims > 3 || m.w < projected[1].h || m.h < projected[0].h
                || (m.c != 1 && m.c != num_heads)
                || (m.elemsize != 4u && !(m.elemsize == 2u && !quantize_term && (opt.use_bf16_storage || opt.use_fp16_storage))))
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  invalid attention mask shape or storage");
                return -1;
            }
            projected[3] = m;
        }

        CudaMat context;
        context.create(width, projected[0].h, num_heads, projected[0].elemsize, workspace);
        CudaMat& output = output_blobs[0];
        output.create(qdim, input_blobs[q].h, bytes, opt.blob_cudaallocator);
        if (context.empty() || output.empty())
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  context or output allocation failed");
            return -100;
        }

        const CudaMat* inputs[] = {&input_blobs[q], &input_blobs[k], &input_blobs[v]};
        const CudaMat* past = past_len ? &input_blobs[pk] : nullptr;
        const int ret = multiheadattention_cuda(inputs, past, reuse, projected, context, output, model, scale, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  multiheadattention_cuda returned %d", ret);
            return ret;
        }
        if (kv_cache)
        {
            output_blobs[1] = projected[1];
            output_blobs[2] = projected[2];
        }
        for (int i = 0; i < outputs; i++)
        {
            NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", i, output_blobs[i].w, output_blobs[i].h, output_blobs[i].d, output_blobs[i].c, output_blobs[i].dims);
        }
        NCNN_LOGE("  *  CUDA MultiHeadAttention forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
