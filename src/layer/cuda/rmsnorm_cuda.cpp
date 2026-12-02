// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_cuda.h"

namespace ncnn {

RMSNorm_cuda::RMSNorm_cuda()
{
    support_cuda = true;
}

int RMSNorm_cuda::load_model(const ModelBin& mb)
{
    const int ret = RMSNorm::load_model(mb);
    if (ret != 0 || !affine)
        return ret;

    if (gamma_data.elemsize != sizeof(float) || gamma_data.w != affine_size)
        return -1;

    gamma_data_cuda.release();
    gamma_data_cuda.create(affine_size);
    if (gamma_data_cuda.empty())
        return -100;

    const size_t bytes = affine_size * sizeof(float);
    if (cudaMemcpy(gamma_data_cuda.gpu_data, gamma_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;

    return 0;
}

int RMSNorm_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    return forward_cuda(bottom_top_blob);
}

} // namespace ncnn
