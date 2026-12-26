// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_TILE_CUDA_H
#define NCNN_TILE_CUDA_H

#include "tile.h"

#if NCNN_CUDA

namespace ncnn {

    int tile_cuda(const CudaMat& input_blob, CudaMat& output_blob, int repeat_w, int repeat_h, int repeat_d, int repeat_c, CudaCompute& cmd, const Option& opt);

    class Tile_cuda : public Tile
    {
    public:
        Tile_cuda();

        using Tile::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_TILE_CUDA_H
