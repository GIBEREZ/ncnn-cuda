// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reorg_cuda.h"

#if NCNN_CUDA

#include <limits.h>

#ifndef NCNN_REORG_CUDA_DEBUG
#define NCNN_REORG_CUDA_DEBUG 0
#endif

namespace ncnn {

    Reorg_cuda::Reorg_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
    }

    int Reorg_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
    {
#if NCNN_REORG_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Reorg forward  stride=%d mode=%d", stride, mode);
#endif

        if (bottom_blob.empty() || bottom_blob.gpu_data == nullptr || bottom_blob.dims != 3
            || bottom_blob.w <= 0 || bottom_blob.h <= 0 || bottom_blob.c <= 0)
        {
            NCNN_LOGE("  *  Reorg forward error: input must be a non-empty 3D tensor");
            return -1;
        }
        if (bottom_blob.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  Reorg forward error: only FP32 input is supported");
            return -1;
        }
        if (stride <= 0 || stride > INT_MAX / stride)
        {
            NCNN_LOGE("  *  Reorg forward error: invalid stride=%d", stride);
            return -1;
        }
        if (mode < 0 || mode > 1)
        {
            NCNN_LOGE("  *  Reorg forward error: invalid mode=%d", mode);
            return -1;
        }

        const int stride_squared = stride * stride;
        if (bottom_blob.c > INT_MAX / stride_squared)
        {
            NCNN_LOGE("  *  Reorg forward error: output channel count overflows");
            return -1;
        }

        const int outw = bottom_blob.w / stride;
        const int outh = bottom_blob.h / stride;
        const int outc = bottom_blob.c * stride_squared;
        if (outw <= 0 || outh <= 0 || outc <= 0)
        {
            NCNN_LOGE("  *  Reorg forward error: stride=%d is larger than the input spatial shape", stride);
            return -1;
        }

        const bool reuse_output = top_blob.dims == 3
                                  && top_blob.w == outw
                                  && top_blob.h == outh
                                  && top_blob.c == outc
                                  && top_blob.elemsize == sizeof(float)
                                  && top_blob.gpu_data != nullptr
                                  && top_blob.gpu_data != bottom_blob.gpu_data;
        if (!reuse_output)
            top_blob.create(outw, outh, outc, sizeof(float));

        if (top_blob.empty() || top_blob.gpu_data == nullptr || top_blob.gpu_data == bottom_blob.gpu_data)
        {
            NCNN_LOGE("  *  Reorg forward error: output allocation failed");
            return -100;
        }

        const int ret = reorg_cuda(bottom_blob, top_blob, stride, mode);
        if (ret != 0)
        {
            NCNN_LOGE("  *  Reorg forward error: CUDA execution failed ret=%d", ret);
            return ret;
        }

#if NCNN_REORG_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
        NCNN_LOGE("  *  CUDA Reorg forward done");
#endif

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
