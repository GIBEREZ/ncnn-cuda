// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SWISH_CUDA_H
#define NCNN_SWISH_CUDA_H

#include "layer.h"

namespace ncnn {

int swish_cuda(const CudaMat& input_blob, CudaMat& output_blob);
int swish_cuda_inplace(CudaMat& input_blob);

class Swish_cuda : public Layer
{
public:
    Swish_cuda();

    using Layer::forward;
    int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

    using Layer::forward_inplace;
    int forward_inplace(CudaMat& input_blob, const Option& opt) const override;
};

} // namespace ncnn

#endif // NCNN_SWISH_CUDA_H
