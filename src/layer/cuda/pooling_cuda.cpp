// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_cuda.h"

namespace ncnn {

Pooling_cuda::Pooling_cuda()
{
    support_cuda = true;
}

int Pooling_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const
{
    (void)opt;
    return forward_cuda(bottom_blob, top_blob);
}

} // namespace ncnn
