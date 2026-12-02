// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INSTANCENORM_CUDA_H
#define LAYER_INSTANCENORM_CUDA_H

#include "instancenorm.h"

namespace ncnn {

class InstanceNorm_cuda : public InstanceNorm
{
public:
    InstanceNorm_cuda();

    int load_model(const ModelBin& mb) override;

    using InstanceNorm::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;

    using InstanceNorm::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;

private:
    int forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob) const;

    CudaMat gamma_data_cuda;
    CudaMat beta_data_cuda;
};

} // namespace ncnn

#endif // LAYER_INSTANCENORM_CUDA_H
