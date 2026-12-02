// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_LAYERNORM_CUDA_H
#define LAYER_LAYERNORM_CUDA_H

#include "layernorm.h"

namespace ncnn {

class LayerNorm_cuda : public LayerNorm
{
public:
    LayerNorm_cuda();

    int load_model(const ModelBin& mb) override;

    using LayerNorm::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;

private:
    int forward_cuda(CudaMat& bottom_top_blob) const;

    CudaMat gamma_data_cuda;
    CudaMat beta_data_cuda;
};

} // namespace ncnn

#endif // LAYER_LAYERNORM_CUDA_H
