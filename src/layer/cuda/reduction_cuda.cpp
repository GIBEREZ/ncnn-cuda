// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reduction_cuda.h"

namespace ncnn {

Reduction_cuda::Reduction_cuda()
{
    support_cuda = true;
}

int Reduction_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
    return forward_cuda(bottom_blob, top_blob);
}

} // namespace ncnn
