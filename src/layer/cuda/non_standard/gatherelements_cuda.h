// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GATHERELEMENTS_CUDA_H
#define NCNN_GATHERELEMENTS_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // The caller validates the layouts and maps the axis to a w,h,d,c slot.
    int gatherelements_cuda(const CudaMat& data, const CudaMat& indices, CudaMat& output_blob, int slot, CudaCompute& cmd, const Option& opt);

    class GatherElements_cuda : public Layer
    {
    public:
        GatherElements_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

        // Param 0 counts from the outermost dimension. Negative axes count from w.
        int axis;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_GATHERELEMENTS_CUDA_H
