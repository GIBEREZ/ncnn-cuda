// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_THRESHOLD_CUDA_H
#define NCNN_THRESHOLD_CUDA_H

#include "threshold.h"

#if NCNN_CUDA

namespace ncnn {

    int threshold_cuda(const CudaMat& input_blob, CudaMat& output_blob, float threshold, CudaCompute& cmd, const Option& opt);

    class Threshold_cuda : public Threshold
    {
    public:
        Threshold_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_THRESHOLD_CUDA_H
