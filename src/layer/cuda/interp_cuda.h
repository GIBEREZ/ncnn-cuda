// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_INTERP_CUDA_H
#define NCNN_INTERP_CUDA_H

#include "interp.h"

#if NCNN_CUDA

namespace ncnn {

    int interp_cuda_forward(const CudaMat& bottom, CudaMat& top, int resize_type,
                            float scale_x, float scale_y, int align_corner);

    class Interp_cuda : public Interp
    {
    public:
        Interp_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

    private:
        int forward_cuda(const CudaMat& bottom, CudaMat& top, int outw, int outh, const Option& opt) const;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_INTERP_CUDA_H
