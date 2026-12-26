// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PIXELSHUFFLE_CUDA_H
#define NCNN_PIXELSHUFFLE_CUDA_H

#include "pixelshuffle.h"

#if NCNN_CUDA

namespace ncnn {

    int pixelshuffle_cuda(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor, int mode, CudaCompute& cmd, const Option& opt);

    class PixelShuffle_cuda : public PixelShuffle
    {
    public:
        PixelShuffle_cuda();

        using PixelShuffle::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_PIXELSHUFFLE_CUDA_H
