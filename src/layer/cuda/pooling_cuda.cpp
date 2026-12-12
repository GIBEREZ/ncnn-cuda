// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Pooling_cuda::Pooling_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Pooling_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Pooling forward  type=%d kernel=%dx%d stride=%dx%d pad=%d,%d,%d,%d mode=%d include_pad=%d global=%d adaptive=%d out=%dx%d",
                  pooling_type, kernel_w, kernel_h, stride_w, stride_h, pad_left, pad_right, pad_top, pad_bottom,
                  pad_mode, avgpool_count_include_pad, global_pooling, adaptive_pooling, out_w, out_h);
        if (input_blob.empty() || !input_blob.gpu_data || (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed  empty input or unsupported storage");
            return -1;
        }

        const int ret = pooling_cuda(*this, input_blob, output_blob, opt);
        if (ret == -100 || (ret == 0 && output_blob.empty()))
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed  could not create output tensor");
            return -100;
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Pooling forward failed  kernel launch returned %s", cudaGetErrorString((cudaError_t)ret));
            return -1;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Pooling forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
