// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ROTARYEMBED_CUDA_H
#define NCNN_ROTARYEMBED_CUDA_H

#include "rotaryembed.h"

#if NCNN_CUDA

namespace ncnn {

    int rotaryembed_cuda(const CudaMat& bottom_blob, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& top_blob, int interleaved, const Option& opt);

    class RotaryEmbed_cuda : public RotaryEmbed
    {
    public:
        RotaryEmbed_cuda();

        using RotaryEmbed::forward;
        int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ROTARYEMBED_CUDA_H
