// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ROIPOOLING_CUDA_H
#define NCNN_ROIPOOLING_CUDA_H

#include "roipooling.h"

#if NCNN_CUDA

namespace ncnn {

    int roipooling_cuda(const CudaMat& input_blob, const CudaMat& roi, CudaMat& output_blob, float spatial_scale, CudaCompute& cmd, const Option& opt);

    class ROIPooling_cuda : public ROIPooling
    {
    public:
        ROIPooling_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ROIPOOLING_CUDA_H
