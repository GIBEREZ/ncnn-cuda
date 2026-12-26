// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_REDUCTION_CUDA_H
#define NCNN_REDUCTION_CUDA_H

#include "reduction.h"

#if NCNN_CUDA
namespace ncnn {

    int reduction_cuda(const Reduction& layer, const CudaMat& input_blob, CudaMat& output_blob,
                       bool reduce_w, bool reduce_h, bool reduce_d, bool reduce_c, CudaCompute& cmd, const Option& opt);

    class Reduction_cuda : public Reduction
    {
    public:
        Reduction_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_REDUCTION_CUDA_H
