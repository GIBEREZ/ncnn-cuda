// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "split_cuda.h"

#if NCNN_CUDA

namespace ncnn {

Split_cuda::Split_cuda()
{
    support_cuda = true;
}

int Split_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    const CudaMat& bottom_blob = bottom_blobs[0];
    for (size_t i = 0; i < top_blobs.size(); i++)
    {
        top_blobs[i] = bottom_blob;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
