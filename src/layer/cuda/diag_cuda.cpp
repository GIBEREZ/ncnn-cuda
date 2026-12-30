// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "diag_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Diag_cuda::Diag_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Diag_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Diag forward  diagonal=%d", diagonal);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Diag forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Diag forward failed  invalid storage or precision options");
            return -1;
        }

        const bool extract = input_blob.dims == 2;
        if (!extract && input_blob.dims != 1)
        {
            NCNN_LOGE("  *  CUDA Diag forward failed  expected vector or matrix");
            return -1;
        }
        const bool empty = extract && (diagonal >= input_blob.w || diagonal <= -input_blob.h);
        if (empty)
        {
            // Match the CPU's successful zero-length diagonal.
            output_blob.release();
        }
        else
        {
            if (extract)
            {
                const int rows = input_blob.h + (diagonal < 0 ? diagonal : 0);
                const int cols = input_blob.w - (diagonal > 0 ? diagonal : 0);
                output_blob.create(rows < cols ? rows : cols, input_blob.elemsize, opt.blob_cudaallocator);
            }
            else
            {
                const long long width = input_blob.w + (diagonal < 0 ? -(long long)diagonal : (long long)diagonal);
                if (width > 46340)
                {
                    NCNN_LOGE("  *  CUDA Diag forward failed  matrix exceeds CudaMat element limit");
                    return -1;
                }
                output_blob.create((int)width, (int)width, input_blob.elemsize, opt.blob_cudaallocator);
            }
            if (output_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Diag forward failed  output allocation failed");
                return -100;
            }
            const int ret = diag_cuda(input_blob, output_blob, diagonal, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Diag forward failed  diag_cuda returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Diag forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
