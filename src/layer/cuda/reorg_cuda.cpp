// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reorg_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    Reorg_cuda::Reorg_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Reorg_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Reorg forward  stride=%d mode=%d", stride, mode);

        if (input_blob.empty() || input_blob.gpu_data == nullptr || input_blob.dims != 3
            || input_blob.w <= 0 || input_blob.h <= 0 || input_blob.c <= 0)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  input must be a non-empty 3D tensor");
            return -1;
        }
        if (input_blob.elemsize != sizeof(float) && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  expected FP32, INT8 or enabled FP16/BF16 pack1 input");
            return -1;
        }
        if (stride <= 0 || stride > INT_MAX / stride)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  invalid stride=%d", stride);
            return -1;
        }
        if (mode < 0 || mode > 1)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  invalid mode=%d", mode);
            return -1;
        }

        const int stride_squared = stride * stride;
        if (input_blob.c > INT_MAX / stride_squared)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  output channel count overflows");
            return -1;
        }

        const int outw = input_blob.w / stride;
        const int outh = input_blob.h / stride;
        const int outc = input_blob.c * stride_squared;
        if (outw <= 0 || outh <= 0 || outc <= 0)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  stride=%d is larger than the input spatial shape", stride);
            return -1;
        }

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

        if (output_blob.empty() || output_blob.gpu_data == nullptr || output_blob.gpu_data == input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  output allocation failed");
            return -100;
        }

        const int ret = reorg_cuda(input_blob, output_blob, stride, mode, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  reorg_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Reorg forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
