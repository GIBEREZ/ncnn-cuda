// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ERF_CUDA_H
#define NCNN_ERF_CUDA_H

#include "erf.h"

#if NCNN_CUDA

namespace ncnn {

    int erf_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);
    int erf_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt);

    class Erf_cuda : public Erf
    {
    public:
        Erf_cuda();

        using Erf::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Erf::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ERF_CUDA_H
