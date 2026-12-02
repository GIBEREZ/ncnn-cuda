// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_cuda.h"

namespace ncnn {

InstanceNorm_cuda::InstanceNorm_cuda()
{
    support_cuda = true;
}

int InstanceNorm_cuda::load_model(const ModelBin& mb)
{
    int ret = InstanceNorm::load_model(mb);
    if (ret != 0 || !affine)
        return ret;

    // Upload only the coefficients in the model, excluding CUDA allocation padding.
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

int InstanceNorm_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
{
    if (!bottom_blob.gpu_data || bottom_blob.empty() || bottom_blob.elemsize != sizeof(float))
        return -1;

    CudaMat output;
    output.create_like(bottom_blob);
    if (!output.gpu_data)
        return -100;

    const int ret = forward_cuda(bottom_blob, output);
    if (ret == 0)
        top_blob = output;

    return ret;
}

} // namespace ncnn
