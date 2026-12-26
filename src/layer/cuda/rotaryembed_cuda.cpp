// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rotaryembed_cuda.h"

#if NCNN_CUDA
#include "rmsnorm_cuda.h"
#include <algorithm>

namespace ncnn {

    RotaryEmbed_cuda::RotaryEmbed_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int RotaryEmbed_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA RotaryEmbed forward  interleaved=%d", interleaved);

        if (input_blobs.size() != 3)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  expected 3 inputs, got %zu", input_blobs.size());
            return -1;
        }

        const CudaMat& input_blob = input_blobs[0];
        const CudaMat& cos_cache = input_blobs[1];
        const CudaMat& sin_cache = input_blobs[2];
        const bool low_storage = opt.use_bf16_storage || opt.use_fp16_storage;
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.dims < 1 || input_blob.dims > 4
            || (input_blob.dims == 4 && input_blob.d != 1) || (input_blob.elemsize != 4u && !(low_storage && input_blob.elemsize == 2u)))
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  invalid input tensor");
            return -1;
        }
        if (cos_cache.empty() || sin_cache.empty() || !cos_cache.gpu_data || !sin_cache.gpu_data
            || (cos_cache.elemsize != 4u && !(low_storage && cos_cache.elemsize == 2u))
            || (sin_cache.elemsize != 4u && !(low_storage && sin_cache.elemsize == 2u)))
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  invalid cos/sin cache");
            return -1;
        }
        if (output_blobs.empty())
            output_blobs.resize(1);

        CudaMat& output_blob = output_blobs[0];
        const bool output_matches = !output_blob.empty() && output_blob.gpu_data
                                    && output_blob.allocator == opt.blob_cudaallocator
                                    && output_blob.dims == input_blob.dims
                                    && output_blob.w == input_blob.w
                                    && output_blob.h == input_blob.h
                                    && output_blob.d == input_blob.d
                                    && output_blob.c == input_blob.c
                                    && output_blob.elemsize == input_blob.elemsize;
        if (!output_matches)
        {
            output_blob.release();
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  cannot allocate output tensor");
            return -100;
        }

        const int ret = rotaryembed_cuda(input_blob, cos_cache, sin_cache, output_blob, interleaved, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  rotaryembed_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA RotaryEmbed forward done");

        return 0;
    }

    int RotaryEmbed_cuda::forward_rmsnorm_permute(const RMSNorm_cuda& norm, const CudaMat& input_blob, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA RotaryEmbed forward  rmsnorm_permute=1 eps=%g rotary_dim=%d", norm.eps, cos_cache.w);

        // One input channel per token, one output channel per head.
        const size_t token_size = (size_t)128 * input_blob.h;
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.dims != 3 || input_blob.w != 128
            || input_blob.elemsize != 2u || input_blob.cstep < token_size
            || input_blob.alloc_bytes / 2 < token_size || (size_t)(input_blob.c - 1) > (input_blob.alloc_bytes / 2 - token_size) / input_blob.cstep
            || (!opt.use_bf16_storage && !opt.use_fp16_storage))
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  expected 16-bit input with head width 128");
            return -1;
        }

        if (!norm.affine || norm.affine_size != input_blob.w || norm.gamma_cuda().w != input_blob.w || !norm.gamma_cuda().gpu_data)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  missing per-head RMSNorm weights");
            return -1;
        }

        if (interleaved || cos_cache.empty() || sin_cache.empty() || !cos_cache.gpu_data || !sin_cache.gpu_data
            || cos_cache.c != 1 || sin_cache.c != 1 || cos_cache.d != 1 || sin_cache.d != 1
            || cos_cache.w > input_blob.w || cos_cache.w % 8 != 0 || sin_cache.w != cos_cache.w
            || cos_cache.h != input_blob.c || sin_cache.h != input_blob.c
            || cos_cache.elemsize != 2u || sin_cache.elemsize != 2u
            || (size_t)cos_cache.w * cos_cache.h > std::min(cos_cache.alloc_bytes, sin_cache.alloc_bytes) / 2)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  expected non-interleaved full-width 16-bit caches");
            return -1;
        }

        CudaMat result;
        result.create(input_blob.w, input_blob.c, input_blob.h, input_blob.elemsize, opt.blob_cudaallocator);
        if (result.empty())
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  output allocation failed");
            return -100;
        }

        const int ret = rotaryembed_rmsnorm_cuda(input_blob, norm.gamma_cuda(), norm.eps, cos_cache, sin_cache, result, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  rotaryembed_rmsnorm_cuda returned %d", ret);
            return ret;
        }

        output_blob = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA RotaryEmbed forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
