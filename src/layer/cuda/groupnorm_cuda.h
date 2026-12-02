// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_GROUPNORM_CUDA_H
#define LAYER_GROUPNORM_CUDA_H

#include "groupnorm.h"

namespace ncnn {

class GroupNorm_cuda : public GroupNorm
{
public:
    GroupNorm_cuda();

    int load_model(const ModelBin& mb) override;

    using GroupNorm::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;

private:
    int forward_cuda(CudaMat& bottom_top_blob) const;

    CudaMat gamma_data_cuda;
    CudaMat beta_data_cuda;
};

} // namespace ncnn

#endif // LAYER_GROUPNORM_CUDA_H
