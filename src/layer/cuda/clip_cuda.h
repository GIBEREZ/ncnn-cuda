// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CLIP_CUDA_H
#define NCNN_CLIP_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int clip_cuda(const CudaMat& input_blob, CudaMat& output_blob, float min, float max, CudaCompute& cmd, const Option& opt);
    int clip_cuda_inplace(CudaMat& input_blob, float min, float max, CudaCompute& cmd, const Option& opt);

    class Clip_cuda : public Layer
    {
    public:
        Clip_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    public:
        float min;
        float max;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CLIP_CUDA_H
