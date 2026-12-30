// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pixelshuffle_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    PixelShuffle_cuda::PixelShuffle_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int PixelShuffle_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA PixelShuffle forward  upscale_factor=%d mode=%d", upscale_factor, mode);

        if (input_blob.dims != 3 || input_blob.w <= 0 || input_blob.h <= 0 || input_blob.c <= 0 || input_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  input must be a non-empty 3D tensor");
            return -1;
        }
        if (input_blob.elemsize != sizeof(float) && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  expected FP32, INT8 or enabled FP16/BF16 pack1 input");
            return -1;
        }
        if (upscale_factor <= 0 || upscale_factor > INT_MAX / upscale_factor)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  invalid upscale_factor=%d", upscale_factor);
            return -1;
        }
        if (mode < 0 || mode > 1)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  invalid mode=%d", mode);
            return -1;
        }

        const int factor_squared = upscale_factor * upscale_factor;
        if (input_blob.c < factor_squared)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  input channels=%d is smaller than upscale_factor^2=%d",
                      input_blob.c, factor_squared);
            return -1;
        }
        if (input_blob.w > INT_MAX / upscale_factor || input_blob.h > INT_MAX / upscale_factor)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  output shape overflows");
            return -1;
        }

        const int outw = input_blob.w * upscale_factor;
        const int outh = input_blob.h * upscale_factor;
        // CPU PixelShuffle consumes complete phase groups only, in both modes.
        const int outc = input_blob.c / factor_squared;

        const bool reuse_output = output_blob.dims == 3
                                  && output_blob.w == outw
                                  && output_blob.h == outh
                                  && output_blob.c == outc
                                  && output_blob.elemsize == input_blob.elemsize
                                  && output_blob.allocator == opt.blob_cudaallocator
                                  && output_blob.gpu_data != nullptr
                                  && output_blob.gpu_data != input_blob.gpu_data;
        if (!reuse_output)
            output_blob.create(outw, outh, outc, input_blob.elemsize, opt.blob_cudaallocator);

        if (output_blob.empty() || output_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  output allocation failed");
            return -100;
        }

        const int ret = pixelshuffle_cuda(input_blob, output_blob, upscale_factor, mode, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  pixelshuffle_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA PixelShuffle forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
