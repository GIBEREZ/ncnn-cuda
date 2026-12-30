// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "threshold_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Threshold_cuda::Threshold_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Threshold_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Threshold forward  threshold=%.6g", threshold);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Threshold forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Threshold forward failed  invalid storage or precision options");
            return -1;
        }
        output_blob.create_like(input_blob, opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Threshold forward failed  output allocation failed");
            return -100;
        }
        const int ret = threshold_cuda(input_blob, output_blob, threshold, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Threshold forward failed  threshold_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Threshold forward done");
        return 0;
    }

    int Threshold_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Threshold inplace  threshold=%.6g", threshold);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Threshold inplace failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Threshold inplace failed  invalid storage or precision options");
            return -1;
        }
        const int ret = threshold_cuda(input_blob, input_blob, threshold, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Threshold inplace failed  threshold_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Threshold inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
