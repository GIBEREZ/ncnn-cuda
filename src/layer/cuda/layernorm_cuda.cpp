// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "layernorm_cuda.h"

namespace ncnn {

LayerNorm_cuda::LayerNorm_cuda()
{
    support_cuda = true;
}

int LayerNorm_cuda::load_model(const ModelBin& mb)
{
    const int ret = LayerNorm::load_model(mb);
    if (ret != 0)
        return ret;

    gamma_data_cuda.release();
    beta_data_cuda.release();

    if (!affine)
        return 0;

    if (gamma_data.elemsize != sizeof(float) || beta_data.elemsize != sizeof(float))
        return -1;
    if (gamma_data.w < affine_size || beta_data.w < affine_size)
        return -1;

    gamma_data_cuda.create(affine_size);
    beta_data_cuda.create(affine_size);
    if (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data)
        return -100;

    const size_t bytes = affine_size * sizeof(float);
    if (cudaMemcpy(gamma_data_cuda.gpu_data, gamma_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess
        || cudaMemcpy(beta_data_cuda.gpu_data, beta_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
        return -1;

    return 0;
}

int LayerNorm_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    return forward_cuda(bottom_top_blob);
}

} // namespace ncnn
