// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUMULATIVESUM_CUDA_H
#define NCNN_CUMULATIVESUM_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int cumulativesum_cuda_inplace(CudaMat& input_blob, int axis, CudaCompute& cmd, const Option& opt);

    class CumulativeSum_cuda : public Layer
    {
    public:
        CumulativeSum_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        int axis;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CUMULATIVESUM_CUDA_H
