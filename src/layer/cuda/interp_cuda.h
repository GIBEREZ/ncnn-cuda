// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_INTERP_CUDA_H
#define NCNN_INTERP_CUDA_H

#include "interp.h"

#if NCNN_CUDA

namespace ncnn {

    int interp_cuda(const CudaMat& bottom, CudaMat& top, int resize_type,
                    float scale_x, float scale_y, int align_corner, CudaCompute& cmd, const Option& opt);

    class Interp_cuda : public Interp
    {
    public:
        Interp_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        int run(const CudaMat& bottom, CudaMat& top, int outw, int outh, CudaCompute& cmd, const Option& opt) const;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_INTERP_CUDA_H
