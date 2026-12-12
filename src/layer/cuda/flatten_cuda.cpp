// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flatten_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_FLATTEN_CUDA_DEBUG
#define NCNN_FLATTEN_CUDA_DEBUG 0
#endif

namespace ncnn {

    Flatten_cuda::Flatten_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
    }

    int Flatten_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
#if NCNN_FLATTEN_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Flatten forward  dims=%d", input_blob.dims);
#endif

        if (input_blob.empty() || input_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  input blob is empty");
            return -100;
        }

        const int ret = flatten_cuda(input_blob, output_blob);
        if (ret == -100)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  output allocation failed");
            return ret;
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  ret=%d", ret);
            return ret;
        }

        if (output_blob.empty() || output_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA Flatten forward failed  output blob is empty");
            return -100;
        }

#if NCNN_FLATTEN_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Flatten forward done");
#endif

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
