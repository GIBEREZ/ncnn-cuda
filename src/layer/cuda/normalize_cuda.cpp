// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "normalize_cuda.h"

namespace ncnn {

Normalize_cuda::Normalize_cuda()
{
    support_cuda = true;
}

int Normalize_cuda::load_model(const ModelBin& mb)
{
    const int ret = Normalize::load_model(mb);
    if (ret != 0)
        return ret;

    if (scale_data.elemsize != sizeof(float))
        return -1;

    scale_data_cuda.release();
    scale_data_cuda.create(scale_data_size);
    if (scale_data_cuda.empty())
        return -100;

    const size_t bytes = scale_data_size * sizeof(float);
    if (cudaMemcpy(scale_data_cuda.gpu_data, scale_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;

    return 0;
}

int Normalize_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    return forward_cuda(bottom_top_blob);
}

} // namespace ncnn
