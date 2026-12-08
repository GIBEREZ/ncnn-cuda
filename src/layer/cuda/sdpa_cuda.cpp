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
        cublas_handle_cuda = 0;
    }

    SDPA_cuda::~SDPA_cuda()
    {
        sdpa_cuda_destroy_cublas(cublas_handle_cuda);
    }

    int SDPA_cuda::load_param(const ParamDict& pd)
    {
        const int ret = SDPA::load_param(pd);
        support_cuda = ret == 0 && !int8_scale_term;
        support_fp16_storage = support_cuda;
        support_bf16_storage = support_cuda;
        return ret;
    }

    int SDPA_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
    {
#if !defined(NDEBUG)
        NCNN_LOGE("  *  Running CUDA SDPA forward  attn_mask=%d scale=%.6f kv_cache=%d int8_scale_term=%d", attn_mask, scale, kv_cache, int8_scale_term);
#endif

        if (int8_scale_term)
        {
            NCNN_LOGE("  *  CUDA SDPA forward error: int8 storage is outside the FP32 CUDA scope");
            return -1;
        }

        const int required_nonempty_bottom_blobs = attn_mask ? 4 : 3;
        const int required_bottom_blobs = required_nonempty_bottom_blobs + (kv_cache ? 2 : 0);
        const int required_top_blobs = kv_cache ? 3 : 1;
        if ((int)bottom_blobs.size() < required_bottom_blobs || (int)top_blobs.size() < required_top_blobs)
        {
            NCNN_LOGE("  *  CUDA SDPA forward error: missing input or output blob");
            return -1;
        }

        const size_t elemsize = bottom_blobs[0].elemsize;
        const bool low_storage = opt.use_bf16_storage || opt.use_fp16_storage;
        for (int i = 0; i < required_nonempty_bottom_blobs; i++)
        {
            if (bottom_blobs[i].empty() || bottom_blobs[i].gpu_data == 0
                    || (bottom_blobs[i].elemsize != 4u && !(low_storage && bottom_blobs[i].elemsize == 2u))
                    || (i < 3 && bottom_blobs[i].elemsize != elemsize))
            {
                NCNN_LOGE("  *  CUDA SDPA forward error: input_blob[%d] has invalid storage or mismatched Q/K/V type", i);
                return -1;
            }
        }
        if (kv_cache)
        {
            const int first_cache_blob = required_nonempty_bottom_blobs;
            const bool past_key_empty = bottom_blobs[first_cache_blob].empty();
            const bool past_value_empty = bottom_blobs[first_cache_blob + 1].empty();
            if (past_key_empty != past_value_empty
                    || (!past_key_empty && (bottom_blobs[first_cache_blob].gpu_data == 0
                                            || bottom_blobs[first_cache_blob + 1].gpu_data == 0
                                            || bottom_blobs[first_cache_blob].elemsize != elemsize
                                            || bottom_blobs[first_cache_blob + 1].elemsize != elemsize)))
            {
                NCNN_LOGE("  *  CUDA SDPA forward error: past key and value must match current K/V storage and be present together");
                return -1;
            }
        }

        CudaMat& top_blob = top_blobs[0];
        const int out_embed_dim = bottom_blobs[2].w;
        const int src_seqlen = bottom_blobs[0].h;
        const int num_heads = bottom_blobs[0].c;
        const bool reuse_output = top_blob.gpu_data && top_blob.dims == 3 && top_blob.w == out_embed_dim
                                  && top_blob.h == src_seqlen && top_blob.c == num_heads
                                  && top_blob.elemsize == elemsize;
        if (!reuse_output)
        {
            CudaMat output(out_embed_dim, src_seqlen, num_heads, elemsize);
            if (!output.gpu_data)
            {
                NCNN_LOGE("  *  CUDA SDPA forward error: output allocation failed");
                return -100;
            }
            top_blob = output;
        }
        int ret;
        {
            // Queue each series of workspace writes and reads together on the legacy stream.
            std::lock_guard<std::mutex> lock(submission_mutex);
            ret = forward_cuda(bottom_blobs, top_blobs, opt);
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA SDPA forward error: CUDA execution failed ret=%d", ret);
            return ret;
        }

#if !defined(NDEBUG)
        for (int i = 0; i < required_top_blobs; i++)
        {
            NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", i, top_blobs[i].w, top_blobs[i].h,
                      top_blobs[i].d, top_blobs[i].c, top_blobs[i].dims);
        }
        NCNN_LOGE("  *  CUDA SDPA forward done");
#endif

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
