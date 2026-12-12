// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONCAT_CUDA_H
#define NCNN_CONCAT_CUDA_H

#include "layer.h"

#if NCNN_CUDA
namespace ncnn {

    int concat_cuda(const std::vector<CudaMat>& inputs, CudaMat& output, int axis);

    class Concat_cuda : public Layer
    {
    public:
        Concat_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

        int axis;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_CONCAT_CUDA_H
