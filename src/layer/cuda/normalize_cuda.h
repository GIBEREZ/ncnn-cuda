// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_NORMALIZE_CUDA_H
#define LAYER_NORMALIZE_CUDA_H

#include "normalize.h"

namespace ncnn {

class Normalize_cuda : public Normalize
{
public:
    Normalize_cuda();

    int load_model(const ModelBin& mb) override;

    using Normalize::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;

private:
    int forward_cuda(CudaMat& bottom_top_blob) const;

    CudaMat scale_data_cuda;
    mutable CudaMat coeff_cuda;
};

} // namespace ncnn

#endif // LAYER_NORMALIZE_CUDA_H
