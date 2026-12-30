// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_POOLING3D_CUDA_H
#define NCNN_POOLING3D_CUDA_H

#include "pooling3d.h"

#if NCNN_CUDA

namespace ncnn {

    struct Pooling3DCudaWindow
    {
        int left, top, front;
        int padded_w, padded_h, padded_d;
    };

    int pooling3d_cuda(
        const Pooling3D& layer, const CudaMat& input_blob, const Pooling3DCudaWindow& window,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class Pooling3D_cuda : public Pooling3D
    {
    public:
        Pooling3D_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_POOLING3D_CUDA_H
