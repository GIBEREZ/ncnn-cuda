// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SLICE_CUDA_H
#define NCNN_SLICE_CUDA_H

#include "slice.h"

#if NCNN_CUDA

#include <vector>

namespace ncnn {

    int slice_cuda(const CudaMat& input_blob, std::vector<CudaMat>& output_blobs, int slot, CudaCompute& cmd, const Option& opt);

    class Slice_cuda : public Slice
    {
    public:
        Slice_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SLICE_CUDA_H
