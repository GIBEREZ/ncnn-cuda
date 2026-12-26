// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CAST_CUDA_H
#define NCNN_CAST_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int cast_cuda(const CudaMat& input_blob, CudaMat& output_blob, int type_from, int type_to, CudaCompute& cmd, const Option& opt);

    class Cast_cuda : public Layer
    {
    public:
        Cast_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        // CUDA element type
        // 0 = auto
        // 1 = float32
        // 2 = half16
        // 3 = int8
        // 4 = bfloat16
        int type_from;
        int type_to;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CAST_CUDA_H
