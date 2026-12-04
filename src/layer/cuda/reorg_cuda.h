// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_REORG_CUDA_H
#define NCNN_REORG_CUDA_H

#include "reorg.h"

#if NCNN_CUDA

namespace ncnn {

    int reorg_cuda(const CudaMat& bottom_blob, CudaMat& top_blob, int stride, int mode);

    class Reorg_cuda : public Reorg
    {
    public:
        Reorg_cuda();

        using Reorg::forward;
        int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_REORG_CUDA_H
