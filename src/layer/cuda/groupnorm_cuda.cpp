// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "groupnorm_cuda.h"

namespace ncnn {

GroupNorm_cuda::GroupNorm_cuda()
{
    support_cuda = true;
}

int GroupNorm_cuda::load_model(const ModelBin& mb)
{
    int ret = GroupNorm::load_model(mb);
    if (ret != 0 || !affine)
        return ret;

    gamma_data_cuda.release();
    beta_data_cuda.release();
    gamma_data_cuda.create(channels);
    beta_data_cuda.create(channels);
    if (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data)
        return -100;

    const size_t bytes = channels * sizeof(float);
    if (cudaMemcpy(gamma_data_cuda.gpu_data, gamma_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(beta_data_cuda.gpu_data, beta_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;

    return 0;
}

int GroupNorm_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    return forward_cuda(bottom_top_blob);
}

} // namespace ncnn
