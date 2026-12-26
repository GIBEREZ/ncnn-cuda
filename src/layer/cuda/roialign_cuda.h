// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ROIALIGN_CUDA_H
#define NCNN_ROIALIGN_CUDA_H

#include "roialign.h"

#if NCNN_CUDA

namespace ncnn {

    int roialign_cuda(const CudaMat& input_blob, const CudaMat& roi, CudaMat& output_blob,
                      float spatial_scale, int sampling_ratio, bool aligned, int version, CudaCompute& cmd, const Option& opt);

    class ROIAlign_cuda : public ROIAlign
    {
    public:
        ROIAlign_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ROIALIGN_CUDA_H
