// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "shufflechannel_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_SHUFFLECHANNEL_CUDA_DEBUG
#define NCNN_SHUFFLECHANNEL_CUDA_DEBUG 0
#endif

namespace ncnn {

    ShuffleChannel_cuda::ShuffleChannel_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
    }

    int ShuffleChannel_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const
    {
#if NCNN_SHUFFLECHANNEL_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA ShuffleChannel forward  group=%d reverse=%d", group, reverse);
#endif

        if (bottom_blob.empty() || bottom_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  ShuffleChannel forward error: input is empty");
            return -1;
        }
        if (bottom_blob.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  ShuffleChannel forward error: only FP32 input is supported");
            return -1;
        }
        if (group <= 0)
        {
            NCNN_LOGE("  *  ShuffleChannel forward error: invalid group=%d", group);
            return -1;
        }

        const int channels = bottom_blob.c;
        if (channels <= 0 || channels % group != 0)
        {
            NCNN_LOGE("  *  ShuffleChannel forward error: channels=%d is not divisible by group=%d", channels, group);
            return -100;
        }

        if (group == 1 || group == channels)
        {
            top_blob = bottom_blob;
        }
        else
        {
            const bool reuse_output = top_blob.dims == bottom_blob.dims
                                      && top_blob.w == bottom_blob.w
                                      && top_blob.h == bottom_blob.h
                                      && top_blob.d == bottom_blob.d
                                      && top_blob.c == bottom_blob.c
                                      && top_blob.elemsize == sizeof(float)
                                      && top_blob.allocator == opt.blob_cudaallocator
                                      && top_blob.gpu_data != nullptr
                                      && top_blob.gpu_data != bottom_blob.gpu_data;
            CudaMat allocated;
            CudaMat& output = reuse_output ? top_blob : allocated;
            if (!reuse_output)
                output.create_like(bottom_blob, opt.blob_cudaallocator);

            if (output.empty() || output.gpu_data == nullptr)
            {
                NCNN_LOGE("  *  ShuffleChannel forward error: output allocation failed");
                return -100;
            }

            const int ret = shufflechannel_cuda(bottom_blob, output, group, reverse);
            if (ret != 0)
            {
                NCNN_LOGE("  *  ShuffleChannel forward error: CUDA execution failed ret=%d", ret);
                return ret;
            }
            if (!reuse_output)
                top_blob = output;
        }

#if NCNN_SHUFFLECHANNEL_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
        NCNN_LOGE("  *  CUDA ShuffleChannel forward done");
#endif

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
