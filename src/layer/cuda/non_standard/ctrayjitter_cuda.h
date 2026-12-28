// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTRAYJITTER_CUDA_H
#define NCNN_CTRAYJITTER_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int ctrayjitter_cuda(CudaMat& output_blob, unsigned int seed, const float* frame_seed, CudaCompute& cmd, const Option& opt);

    class CTRayJitter_cuda : public Layer
    {
    public:
        CTRayJitter_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        int width = 0;
        int height = 0;
        unsigned int seed = 0;
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTRAYJITTER_CUDA_H
