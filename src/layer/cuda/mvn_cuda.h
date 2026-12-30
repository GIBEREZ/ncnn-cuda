// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MVN_CUDA_H
#define NCNN_MVN_CUDA_H

#include "mvn.h"

#if NCNN_CUDA

namespace ncnn {

    int mvn_cuda(const CudaMat& input_blob, CudaMat& output_blob, bool normalize, bool across, float eps, CudaCompute& cmd, const Option& opt);

    class MVN_cuda : public MVN
    {
    public:
        MVN_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_MVN_CUDA_H
