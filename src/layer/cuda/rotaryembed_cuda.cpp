// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rotaryembed_cuda.h"

#if NCNN_CUDA

#include <stdlib.h>

namespace ncnn {

    static bool rotaryembed_cuda_debug_enabled()
    {
        static const bool enabled = getenv("NCNN_CUDA_DEBUG") != 0;
        return enabled;
    }

    RotaryEmbed_cuda::RotaryEmbed_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int RotaryEmbed_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
    {
        const bool debug = rotaryembed_cuda_debug_enabled();
        if (debug)
            NCNN_LOGE("  *  Running CUDA RotaryEmbed forward  interleaved=%d", interleaved);

        if (bottom_blobs.size() != 3)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed: expected 3 inputs, got %zu", bottom_blobs.size());
            return -1;
        }

        const CudaMat& bottom_blob = bottom_blobs[0];
        const CudaMat& cos_cache = bottom_blobs[1];
        const CudaMat& sin_cache = bottom_blobs[2];
        const bool low_storage = opt.use_bf16_storage || opt.use_fp16_storage;
        if (bottom_blob.empty() || !bottom_blob.gpu_data || bottom_blob.dims < 1 || bottom_blob.dims > 4
            || (bottom_blob.dims == 4 && bottom_blob.d != 1) || (bottom_blob.elemsize != 4u && !(low_storage && bottom_blob.elemsize == 2u)))
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed: invalid input tensor");
            return -1;
        }
        if (cos_cache.empty() || sin_cache.empty() || !cos_cache.gpu_data || !sin_cache.gpu_data
            || (cos_cache.elemsize != 4u && !(low_storage && cos_cache.elemsize == 2u))
            || (sin_cache.elemsize != 4u && !(low_storage && sin_cache.elemsize == 2u)))
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed: invalid cos/sin cache");
            return -1;
        }
        if (top_blobs.empty())
            top_blobs.resize(1);

        CudaMat& top_blob = top_blobs[0];
        const bool output_matches = !top_blob.empty() && top_blob.gpu_data
                                    && top_blob.dims == bottom_blob.dims
                                    && top_blob.w == bottom_blob.w
                                    && top_blob.h == bottom_blob.h
                                    && top_blob.d == bottom_blob.d
                                    && top_blob.c == bottom_blob.c
                                    && top_blob.elemsize == bottom_blob.elemsize;
        if (!output_matches)
        {
            top_blob.release();
            top_blob.create_like(bottom_blob);
        }
        if (top_blob.empty() || !top_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed: cannot allocate output tensor");
            return -100;
        }

        const int ret = rotaryembed_cuda(bottom_blob, cos_cache, sin_cache, top_blob, interleaved, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed: kernel launch error %d", ret);
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
            NCNN_LOGE("  *  CUDA RotaryEmbed forward done");
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
