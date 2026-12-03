// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_INTERP_CUDA_H
#define LAYER_INTERP_CUDA_H

#include "interp.h"

#if NCNN_CUDA

namespace ncnn {

class Interp_cuda : public Interp
{
public:
    Interp_cuda();

    int load_param(const ParamDict& pd) override;

    using Interp::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

private:
    int forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob, int outw, int outh) const;
};

} // namespace ncnn

#endif // NCNN_CUDA

#endif // LAYER_INTERP_CUDA_H
