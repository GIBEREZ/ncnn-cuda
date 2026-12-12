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

    int RotaryEmbed_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        const bool debug = rotaryembed_cuda_debug_enabled();
        if (debug)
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
                                    && output_blob.dims == input_blob.dims
                                    && output_blob.w == input_blob.w
                                    && output_blob.h == input_blob.h
                                    && output_blob.d == input_blob.d
                                    && output_blob.c == input_blob.c
                                    && output_blob.elemsize == input_blob.elemsize;
        if (!output_matches)
        {
            output_blob.release();
            output_blob.create_like(input_blob);
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  cannot allocate output tensor");
            return -100;
        }

        const int ret = rotaryembed_cuda(input_blob, cos_cache, sin_cache, output_blob, interleaved, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  kernel launch error %d", ret);
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
            NCNN_LOGE("  *  CUDA RotaryEmbed forward done");
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
