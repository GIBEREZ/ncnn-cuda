// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "multiheadattention_cuda.h"

#if NCNN_CUDA

#include "layer_type.h"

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
        const int ret = MultiHeadAttention::load_param(pd);
        support_cuda = false;
        support_fp16_storage = false;
        support_bf16_storage = false;
        if (ret || quantize_term)
            return ret;
        if (num_heads <= 0 || embed_dim <= 0 || embed_dim % num_heads || weight_data_size <= 0
            || weight_data_size % embed_dim || kdim <= 0 || vdim <= 0 || kdim > INT_MAX / embed_dim || vdim > INT_MAX / embed_dim)
            return -1;

        // The query projection already applies the model's scale. Pass complete
        // K/V tensors so cross-attention can reuse the cache without appending.
        attention.reset(create_layer_cuda(LayerType::SDPA));
        ParamDict params;
        params.set(5, attn_mask);
        params.set(6, 1.f);
        if (!attention)
            return -1;
        attention->cudadev = cudadev;
        if (attention->load_param(params) || !attention->support_cuda)
            return -1;

        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        return 0;
    }

    int MultiHeadAttention_cuda::load_model(const ModelBin& mb)
    {
        if (!support_cuda)
            return -1;
        const int ret = MultiHeadAttention::load_model(mb);
        if (ret)
            return ret;
        for (int i = 0; i < 4; i++)
        {
            weights[i].release();
            biases[i].release();
        }
        return 0;
    }

    int MultiHeadAttention_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        // Projection kernels use float weights and biases for all activation formats.
        Option upload_opt = opt;
        upload_opt.use_fp16_storage = false;
        upload_opt.use_bf16_storage = false;
        const Mat* w[] = {&q_weight_data, &k_weight_data, &v_weight_data, &out_weight_data};
        const Mat* b[] = {&q_bias_data, &k_bias_data, &v_bias_data, &out_bias_data};
        for (int i = 0; i < 4; i++)
        {
            if (w[i]->elemsize != 4u || b[i]->elemsize != 4u)
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention upload_model failed  projection %d requires FP32 weights and bias", i);
                return -1;
            }
            cmd.record_upload(*w[i], weights[i], upload_opt);
            if (weights[i].empty())
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention upload_model failed  projection %d weights upload failed", i);
                return -100;
            }
            cmd.record_upload(*b[i], biases[i], upload_opt);
            if (biases[i].empty())
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention upload_model failed  projection %d bias upload failed", i);
                return -100;
            }
        }
        return 0;
    }

    int MultiHeadAttention_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA MultiHeadAttention forward  embed_dim=%d num_heads=%d scale=%g attn_mask=%d kv_cache=%d",
                  embed_dim, num_heads, scale, attn_mask, kv_cache);
        const int sources = (int)input_blobs.size() - (attn_mask ? 1 : 0) - (kv_cache ? 2 : 0);
        const int outputs = kv_cache ? 3 : 1;
        if (!support_cuda || !attention || sources < 1 || sources > 3 || (int)output_blobs.size() < outputs)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  unsupported model or invalid input/output count");
            return -1;
        }

        int q = 0, k = 0, v = 0, mask = 0, pk = 0, pv = 0;
        resolve_bottom_blob_index((int)input_blobs.size(), q, k, v, mask, pk, pv);
        const size_t bytes = input_blobs[q].elemsize;
        const int width = embed_dim / num_heads;
        const int qdim = weight_data_size / embed_dim;
        const bool narrow = bytes == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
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
            // SDPA requires the three projections to match the cache storage.
            projected[i].create(width, src.h + (past ? past_len : 0), num_heads, kv_cache ? bytes : 4u, allocator);
            if (projected[i].empty() || !projected[i].gpu_data)
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  projection %d allocation failed", i);
                return -100;
            }
            if (kv_cache)
            {
                const int ret = multiheadattention_cuda(src, projected[i], weights[i], biases[i], i ? 1.f : scale, past, cmd, opt);
                if (ret != 0)
                {
                    NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  multiheadattention_cuda returned %d", ret);
                    return ret;
                }
            }
        }
        if (!kv_cache)
        {
            const CudaMat* inputs[] = {&input_blobs[q], &input_blobs[k], &input_blobs[v]};
            const int ret = multiheadattention_cuda_qkv(inputs, projected.data(), weights, biases, scale, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  multiheadattention_cuda_qkv returned %d", ret);
                return ret;
            }
        }
        if (attn_mask)
            projected[3] = input_blobs[mask];

        std::vector<CudaMat> context(1);
        context[0].create(width, projected[0].h, num_heads, projected[0].elemsize, workspace);
        if (context[0].empty() || !context[0].gpu_data)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  context allocation failed");
            return -100;
        }
        // Uncached projections are FP32 and Q already includes the model scale.
        // Fresh 32-float rows and head strides preserve the K/V base alignment.
        const bool compact = !kv_cache && width == 32 && num_heads <= 65535 && projected[0].h >= 8
                             && projected[1].h > 64 && projected[1].h <= 128
                             && (workspace->type != CudaAllocator::Custom
                                 || (reinterpret_cast<size_t>(projected[1].gpu_data) | reinterpret_cast<size_t>(projected[2].gpu_data)) % 16 == 0);
        const int ret = compact ? multiheadattention_cuda_context(projected, context[0], cmd, opt)
                                : attention->forward(projected, context, cmd, opt);
        if (ret || context[0].empty() || !context[0].gpu_data)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  %s returned %d or produced empty output",
                      compact ? "multiheadattention_cuda_context" : "SDPA", ret);
            return ret ? ret : -100;
        }
        CudaMat& output = output_blobs[0];
        output.create(qdim, input_blobs[q].h, bytes, opt.blob_cudaallocator);
        if (output.empty() || !output.gpu_data)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  output allocation failed");
            return -100;
        }
        const int status = multiheadattention_cuda(context[0], output, weights[3], biases[3], 1.f, nullptr, cmd, opt);
        if (status != 0)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  multiheadattention_cuda returned %d", status);
            return status;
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
