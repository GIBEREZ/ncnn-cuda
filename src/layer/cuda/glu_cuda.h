// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GLU_CUDA_H
#define NCNN_GLU_CUDA_H

#include "glu.h"

#if NCNN_CUDA
namespace ncnn {

    int glu_cuda(const CudaMat& input_blob, CudaMat& output_blob, int slot, CudaCompute& cmd, const Option& opt);

    class GLU_cuda : public GLU
    {
    public:
        GLU_cuda();

        using GLU::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_GLU_CUDA_H
