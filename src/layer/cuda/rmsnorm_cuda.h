// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_RMSNORM_CUDA_H
#define LAYER_RMSNORM_CUDA_H

#include "rmsnorm.h"

namespace ncnn {

class RMSNorm_cuda : public RMSNorm
{
public:
    RMSNorm_cuda();

    int load_model(const ModelBin& mb) override;

    using RMSNorm::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;

private:
    int forward_cuda(CudaMat& bottom_top_blob) const;

    CudaMat gamma_data_cuda;
};

} // namespace ncnn

#endif // LAYER_RMSNORM_CUDA_H
