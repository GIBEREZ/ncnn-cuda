// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PERMUTE_CUDA_H
#define NCNN_PERMUTE_CUDA_H

#include "permute.h"

#if NCNN_CUDA

namespace ncnn {

    int permute_cuda(const CudaMat& input_blob, CudaMat& output_blob, int order_type, CudaCompute& cmd, const Option& opt);

    int permute_cuda_16bit(const CudaMat& input_blob, CudaMat& output_blob, const int* axes, CudaCompute& cmd, const Option& opt);

    class Permute_cuda : public Permute
    {
    public:
        Permute_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_PERMUTE_CUDA_H
