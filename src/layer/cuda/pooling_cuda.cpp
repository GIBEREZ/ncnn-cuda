// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Pooling_cuda::Pooling_cuda()
    {
        support_cuda = true;
    }

    int Pooling_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const
    {
#if NCNN_POOLING_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Pooling forward  type=%d kernel=%dx%d stride=%dx%d pad=%d,%d,%d,%d mode=%d include_pad=%d global=%d adaptive=%d out=%dx%d",
                  pooling_type, kernel_w, kernel_h, stride_w, stride_h, pad_left, pad_right, pad_top, pad_bottom,
                  pad_mode, avgpool_count_include_pad, global_pooling, adaptive_pooling, out_w, out_h);
#endif
        if (bottom_blob.empty() || !bottom_blob.gpu_data || bottom_blob.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed: expected a non-empty FP32 input");
            return -1;
        }

        const int ret = pooling_cuda(*this, bottom_blob, top_blob, opt.blob_cudaallocator);
        if (ret == -100 || (ret == 0 && top_blob.empty()))
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed: could not create output tensor");
            return -100;
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed: kernel launch returned %s", cudaGetErrorString((cudaError_t)ret));
            return -1;
        }

#if NCNN_POOLING_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
        NCNN_LOGE("  *  CUDA Pooling forward done");
#endif
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
