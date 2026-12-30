// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_STATISTICSPOOLING_CUDA_H
#define NCNN_STATISTICSPOOLING_CUDA_H

#include "statisticspooling.h"

#if NCNN_CUDA

namespace ncnn {

    int statisticspooling_cuda(const CudaMat& input_blob, CudaMat& output_blob, bool stddev, CudaCompute& cmd, const Option& opt);

    class StatisticsPooling_cuda : public StatisticsPooling
    {
    public:
        StatisticsPooling_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_STATISTICSPOOLING_CUDA_H
