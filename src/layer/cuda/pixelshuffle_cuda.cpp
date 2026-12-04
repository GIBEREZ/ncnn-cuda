// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pixelshuffle_cuda.h"

#if NCNN_CUDA

#include <limits.h>

#ifndef NCNN_PIXELSHUFFLE_CUDA_DEBUG
#define NCNN_PIXELSHUFFLE_CUDA_DEBUG 0
#endif

namespace ncnn {

PixelShuffle_cuda::PixelShuffle_cuda()
{
    one_blob_only = true;
    support_inplace = false;
    support_cuda = true;
}

int PixelShuffle_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
#if NCNN_PIXELSHUFFLE_CUDA_DEBUG
    NCNN_LOGE("  *  Running CUDA PixelShuffle forward  upscale_factor=%d mode=%d", upscale_factor, mode);
#endif

    if (bottom_blob.dims != 3 || bottom_blob.w <= 0 || bottom_blob.h <= 0 || bottom_blob.c <= 0 || bottom_blob.gpu_data == nullptr)
    {
        NCNN_LOGE("  *  PixelShuffle forward error: input must be a non-empty 3D FP32 tensor");
        return -1;
    }
    if (bottom_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  PixelShuffle forward error: only FP32 input is supported");
        return -1;
    }
    if (upscale_factor <= 0 || upscale_factor > 32767)
    {
        NCNN_LOGE("  *  PixelShuffle forward error: invalid upscale_factor=%d", upscale_factor);
        return -1;
    }
    if (mode < 0 || mode > 1)
    {
        NCNN_LOGE("  *  PixelShuffle forward error: invalid mode=%d", mode);
        return -1;
    }

    const int factor_squared = upscale_factor * upscale_factor;
    if (bottom_blob.c % factor_squared != 0)
    {
        NCNN_LOGE("  *  PixelShuffle forward error: input channels=%d is not divisible by upscale_factor^2=%d",
                  bottom_blob.c, factor_squared);
        return -1;
    }
    if (bottom_blob.w > INT_MAX / upscale_factor || bottom_blob.h > INT_MAX / upscale_factor)
    {
        NCNN_LOGE("  *  PixelShuffle forward error: output shape overflows");
        return -1;
    }

    const int outw = bottom_blob.w * upscale_factor;
    const int outh = bottom_blob.h * upscale_factor;
    const int outc = bottom_blob.c / factor_squared;

    const bool reuse_output = top_blob.dims == 3
                              && top_blob.w == outw
                              && top_blob.h == outh
                              && top_blob.c == outc
                              && top_blob.elemsize == sizeof(float)
                              && top_blob.gpu_data != nullptr
                              && top_blob.gpu_data != bottom_blob.gpu_data;
    if (!reuse_output)
        top_blob.create(outw, outh, outc, sizeof(float));

    if (top_blob.empty() || top_blob.gpu_data == nullptr)
    {
        NCNN_LOGE("  *  PixelShuffle forward error: output allocation failed");
        return -100;
    }

    const int ret = pixelshuffle_cuda(bottom_blob, top_blob, upscale_factor, mode);
    if (ret != 0)
    {
        NCNN_LOGE("  *  PixelShuffle forward error: CUDA execution failed ret=%d", ret);
        return ret;
    }

#if NCNN_PIXELSHUFFLE_CUDA_DEBUG
    NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
              top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
    NCNN_LOGE("  *  CUDA PixelShuffle forward done");
#endif

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
