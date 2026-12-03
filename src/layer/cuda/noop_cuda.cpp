// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "noop_cuda.h"

#if NCNN_CUDA

namespace ncnn {

Noop_cuda::Noop_cuda()
{
    support_cuda = true;
}

int Noop_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    NCNN_LOGE("  *  Running CUDA Noop forward  input_count=%d output_count=%d", (int)bottom_blobs.size(), (int)top_blobs.size());

    if (top_blobs.size() > bottom_blobs.size())
    {
        NCNN_LOGE("  *  CUDA Noop forward failed: output count exceeds input count");
        return -1;
    }

    for (size_t i = 0; i < top_blobs.size(); i++)
    {
        top_blobs[i] = bottom_blobs[i];

        const CudaMat& blob = top_blobs[i];
        NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", (int)i, blob.w, blob.h, blob.d, blob.c, blob.dims);
    }

    NCNN_LOGE("  *  CUDA Noop forward done");
    return 0;
}

int Noop_cuda::forward_inplace(std::vector<CudaMat>& bottom_top_blobs, const Option& /*opt*/) const
{
    NCNN_LOGE("  *  Running CUDA Noop inplace  blob_count=%d", (int)bottom_top_blobs.size());

    for (size_t i = 0; i < bottom_top_blobs.size(); i++)
    {
        const CudaMat& blob = bottom_top_blobs[i];
        NCNN_LOGE("  *  inplace output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", (int)i, blob.w, blob.h, blob.d, blob.c, blob.dims);
    }

    NCNN_LOGE("  *  CUDA Noop inplace done");
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
