// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PSROIPOOLING_CUDA_H
#define NCNN_PSROIPOOLING_CUDA_H

#include "psroipooling.h"

#if NCNN_CUDA

namespace ncnn {

    int psroipooling_cuda(const CudaMat& input_blob, const CudaMat& roi, CudaMat& output_blob, float spatial_scale, CudaCompute& cmd, const Option& opt);

    class PSROIPooling_cuda : public PSROIPooling
    {
    public:
        PSROIPooling_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_PSROIPOOLING_CUDA_H
