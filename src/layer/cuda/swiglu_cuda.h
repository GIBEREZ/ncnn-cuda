// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SWIGLU_CUDA_H
#define NCNN_SWIGLU_CUDA_H

#include "swiglu.h"

#if NCNN_CUDA

namespace ncnn {

    int swiglu_cuda(const CudaMat& gate, const CudaMat& up, CudaMat& output_blob, float sigmoid_scale, float up_offset, float activation_limit, CudaCompute& cmd, const Option& opt);

    class SwiGLU_cuda : public SwiGLU
    {
    public:
        SwiGLU_cuda();

        using SwiGLU::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SWIGLU_CUDA_H
