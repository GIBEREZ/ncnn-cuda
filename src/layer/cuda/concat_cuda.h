// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONCAT_CUDA_H
#define NCNN_CONCAT_CUDA_H
#include "layer.h"

namespace ncnn {

int concat_cuda(const std::vector<CudaMat>& bottom_blobs, CudaMat& top_blob, int axis);

class Concat_cuda : public Layer
{
public:
    Concat_cuda();
    int load_param(const ParamDict& pd) override;
    using Layer::forward;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

public:
    int axis;
};

}

#endif // NCNN_CONCAT_CUDA_H
