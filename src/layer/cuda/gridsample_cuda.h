// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GRIDSAMPLE_CUDA_H
#define NCNN_GRIDSAMPLE_CUDA_H

#include "gridsample.h"

#if NCNN_CUDA

namespace ncnn {

    int gridsample_cuda(const CudaMat& input_blob, const CudaMat& grid, CudaMat& output_blob,
                        int sample_type, int padding_mode, bool align_corner, bool permute_fusion, CudaCompute& cmd, const Option& opt);

    class GridSample_cuda : public GridSample
    {
    public:
        GridSample_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_GRIDSAMPLE_CUDA_H
