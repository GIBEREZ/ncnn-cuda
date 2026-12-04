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

int Flatten_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
#if NCNN_FLATTEN_CUDA_DEBUG
    NCNN_LOGE("  *  Running CUDA Flatten forward  dims=%d", bottom_blob.dims);
#endif

    if (bottom_blob.empty() || bottom_blob.gpu_data == nullptr)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  input blob is empty");
        return -100;
    }

    const int ret = flatten_cuda(bottom_blob, top_blob);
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

    if (top_blob.empty() || top_blob.gpu_data == nullptr)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  output blob is empty");
        return -100;
    }

#if NCNN_FLATTEN_CUDA_DEBUG
    NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
    NCNN_LOGE("  *  CUDA Flatten forward done");
#endif

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
