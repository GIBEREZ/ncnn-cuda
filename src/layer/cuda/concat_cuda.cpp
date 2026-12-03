// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "concat_cuda.h"

namespace ncnn {

Concat_cuda::Concat_cuda()
{
    one_blob_only = false;
    support_inplace = false;
    support_cuda = true;
}

int Concat_cuda::load_param(const ParamDict& pd)
{
    axis = pd.get(0, 0);

    return 0;
}

int Concat_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& /*opt*/) const
{
    if (bottom_blobs.empty())
        return -1;

    const int dims = bottom_blobs[0].dims;
    const int positive_axis = axis < 0 ? dims + axis : axis;
    return concat_cuda(bottom_blobs, top_blobs[0], positive_axis);
}

} // namespace ncnn
