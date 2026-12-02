// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swish_cuda.h"

namespace ncnn {

Swish_cuda::Swish_cuda()
{
    one_blob_only = true;
    support_inplace = true;
    support_cuda = true;
}

int Swish_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
{
    return swish_cuda(input_blob, output_blob);
}

int Swish_cuda::forward_inplace(CudaMat& input_blob, const Option& /*opt*/) const
{
    return swish_cuda_inplace(input_blob);
}

} // namespace ncnn
