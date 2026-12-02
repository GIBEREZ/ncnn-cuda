// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "tanh_cuda.h"

namespace ncnn {

int tanh_cuda_inplace(CudaMat& bottom_top_blob);

TanH_cuda::TanH_cuda()
{
    one_blob_only = true;
    support_inplace = true;
    support_cuda = true;
}

int TanH_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    return tanh_cuda_inplace(bottom_top_blob);
}

} // namespace ncnn
