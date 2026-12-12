// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_DEEPCOPY_CUDA_H
#define NCNN_DEEPCOPY_CUDA_H

#include "deepcopy.h"

#if NCNN_CUDA

namespace ncnn {

    int deepcopy_cuda(const CudaMat& input_blob, CudaMat& output_blob);

    class DeepCopy_cuda : public DeepCopy
    {
    public:
        DeepCopy_cuda();

        using DeepCopy::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_DEEPCOPY_CUDA_H
