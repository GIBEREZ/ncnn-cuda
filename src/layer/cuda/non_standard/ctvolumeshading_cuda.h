// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTVOLUMESHADING_CUDA_H
#define NCNN_CTVOLUMESHADING_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int ctvolumeshading_cuda(const CudaMat& colors, const CudaMat& material, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class CTVolumeShading_cuda : public Layer
    {
    public:
        CTVolumeShading_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTVOLUMESHADING_CUDA_H
