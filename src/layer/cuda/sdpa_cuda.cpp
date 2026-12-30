// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    SDPA_cuda::SDPA_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int SDPA_cuda::load_param(const ParamDict& pd)
    {
        const int ret = SDPA::load_param(pd);
        support_cuda = ret == 0 && (!int8_scale_term || NCNN_INT8);
        support_int8_storage = support_cuda && int8_scale_term;
        support_fp16_storage = support_cuda && !int8_scale_term;
        support_bf16_storage = support_cuda && !int8_scale_term;
        return ret;
    }

    int SDPA_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA SDPA forward  attn_mask=%d scale=%.6f kv_cache=%d int8_scale_term=%d", attn_mask, scale, kv_cache, int8_scale_term);

        if (int8_scale_term && (!support_int8_storage || !opt.use_int8_inference || !opt.use_int8_storage || !opt.use_int8_arithmetic))
        {
            NCNN_LOGE("  *  CUDA SDPA forward failed  dynamic INT8 requires INT8 inference, storage and arithmetic");
            return -1;
        }

        const int required_nonempty_bottom_blobs = attn_mask ? 4 : 3;
        const int required_bottom_blobs = required_nonempty_bottom_blobs + (kv_cache ? 2 : 0);
        const int required_top_blobs = kv_cache ? 3 : 1;
        if ((int)input_blobs.size() < required_bottom_blobs || (int)output_blobs.size() < required_top_blobs)
        {
            NCNN_LOGE("  *  CUDA SDPA forward failed  missing input or output blob");
            return -1;
        }

        const size_t elemsize = input_blobs[0].elemsize;
        const bool low_storage = !int8_scale_term && (opt.use_bf16_storage || opt.use_fp16_storage);
        for (int i = 0; i < required_nonempty_bottom_blobs; i++)
        {
            if (input_blobs[i].empty() || input_blobs[i].gpu_data == 0
                || (input_blobs[i].elemsize != 4u && !(low_storage && input_blobs[i].elemsize == 2u))
                || (i < 3 && input_blobs[i].elemsize != elemsize))
            {
                NCNN_LOGE("  *  CUDA SDPA forward failed  input_blob[%d] has invalid storage or mismatched Q/K/V type", i);
                return -1;
            }
        }
        if (kv_cache)
        {
            const int first_cache_blob = required_nonempty_bottom_blobs;
            const bool past_key_empty = input_blobs[first_cache_blob].empty();
            const bool past_value_empty = input_blobs[first_cache_blob + 1].empty();
            if (past_key_empty != past_value_empty
                || (!past_key_empty && (input_blobs[first_cache_blob].gpu_data == 0 || input_blobs[first_cache_blob + 1].gpu_data == 0 || input_blobs[first_cache_blob].elemsize != elemsize || input_blobs[first_cache_blob + 1].elemsize != elemsize)))
            {
                NCNN_LOGE("  *  CUDA SDPA forward failed  past key and value must match current K/V storage and be present together");
                return -1;
            }
        }

        CudaMat& output_blob = output_blobs[0];
        const int out_embed_dim = input_blobs[2].w;
        const int src_seqlen = input_blobs[0].h;
        const int num_heads = input_blobs[0].c;
        bool reuse_output = output_blob.gpu_data && output_blob.dims == 3 && output_blob.w == out_embed_dim
                                  && output_blob.h == src_seqlen && output_blob.c == num_heads
                                  && output_blob.elemsize == elemsize && output_blob.allocator == opt.blob_cudaallocator
                                  && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
        for (size_t i = 0; reuse_output && i < input_blobs.size(); i++)
            reuse_output = output_blob.gpu_data != input_blobs[i].gpu_data;
        if (!reuse_output)
        {
            CudaMat output;
            output.create(out_embed_dim, src_seqlen, num_heads, elemsize, opt.blob_cudaallocator);
            if (!output.gpu_data)
            {
                NCNN_LOGE("  *  CUDA SDPA forward failed  output allocation failed");
                return -100;
            }
            output_blob = output;
        }
        const int ret = sdpa_cuda(input_blobs, output_blobs, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA SDPA forward failed  sdpa_cuda returned %d", ret);
            return ret;
        }

        for (int i = 0; i < required_top_blobs; i++)
        {
            if (output_blobs[i].empty())
            {
                NCNN_LOGE("  *  CUDA SDPA forward failed  output_blob[%d] is empty", i);
                return -100;
            }
            NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", i, output_blobs[i].w, output_blobs[i].h,
                      output_blobs[i].d, output_blobs[i].c, output_blobs[i].dims);
        }
        NCNN_LOGE("  *  CUDA SDPA forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
