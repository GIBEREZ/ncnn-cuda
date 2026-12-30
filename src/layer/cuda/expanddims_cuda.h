// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_EXPANDDIMS_CUDA_H
#define NCNN_EXPANDDIMS_CUDA_H

#include "expanddims.h"

#if NCNN_CUDA

namespace ncnn {

    int expanddims_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class ExpandDims_cuda : public ExpandDims
    {
    public:
        ExpandDims_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_EXPANDDIMS_CUDA_H
