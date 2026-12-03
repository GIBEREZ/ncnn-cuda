// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PACKING_CUDA_H
#define NCNN_PACKING_CUDA_H

#include "packing.h"

namespace ncnn {

int packing_cuda(const CudaMat& bottom_blob, CudaMat& top_blob, int out_elempack, bool use_padding);

class Packing_cuda : public Packing
{
public:
    Packing_cuda();

    int load_param(const ParamDict& pd) override;

    using Packing::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
};

} // namespace ncnn

#endif // NCNN_PACKING_CUDA_H
