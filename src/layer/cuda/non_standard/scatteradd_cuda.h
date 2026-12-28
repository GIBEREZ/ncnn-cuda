// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SCATTERADD_CUDA_H
#define NCNN_SCATTERADD_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int scatteradd_cuda(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, int slot, int tile_width, CudaMat& workspace, CudaCompute& cmd, const Option& opt);

    // [data, int32 indices, src] -> data with src added at indices along axis.
    // ParamDict 0 counts axes from the outside, with -1 denoting width.
    class ScatterAdd_cuda : public Layer
    {
    public:
        ScatterAdd_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

        int axis;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SCATTERADD_CUDA_H
