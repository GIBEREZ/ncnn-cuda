// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ELTWISE_CUDA_H
#define NCNN_ELTWISE_CUDA_H

#include "eltwise.h"

namespace ncnn {

int eltwise_cuda(const std::vector<CudaMat>& bottom_blobs, CudaMat& top_blob, int op_type, const Mat& coeffs);

class Eltwise_cuda : public Eltwise
{
public:
    Eltwise_cuda();

    using Eltwise::forward;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;
};

} // namespace ncnn

#endif // NCNN_ELTWISE_CUDA_H
