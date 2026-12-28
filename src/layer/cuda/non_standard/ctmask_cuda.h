// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTMASK_CUDA_H
#define NCNN_CTMASK_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int ctmask_cuda(const CudaMat& volume, const CudaMat& mask, CudaMat& output_blob,
        float threshold, bool invert, float fill_hu, const float* params, CudaCompute& cmd, const Option& opt);

    class CTMask_cuda : public Layer
    {
    public:
        CTMask_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        float threshold = 0.5f;
        bool invert = false;
        float fill_hu = -1000.f;
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTMASK_CUDA_H
