// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CTEMPTYSPACESKIPPING_CUDA_H
#define NCNN_CTEMPTYSPACESKIPPING_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    // Local XYZ coordinates follow the volume axes. Each field specifies its units.
    struct CTEmptySpaceSkippingVector
    {
        float X, Y, Z;
    };

    struct CTEmptySpaceSkippingGrid
    {
        const float* Data;
        int W, H, D;
        CTEmptySpaceSkippingVector InverseSpacing;
    };

    struct CTEmptySpaceSkippingVolume
    {
        CTEmptySpaceSkippingGrid Grid;
        const float* Table;
        int Last;
        float MinHU, MaxHU, InvRange;
    };

    int ctemptyspaceskipping_cuda(const CTEmptySpaceSkippingVolume& volume, CudaMat& output_blob, const float* range, CudaCompute& cmd, const Option& opt);

    class CTEmptySpaceSkipping_cuda : public Layer
    {
    public:
        CTEmptySpaceSkipping_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
            CudaCompute& cmd, const Option& opt) const override;

    private:
        float min_hu = -1024.f, max_hu = 3071.f;
        CTEmptySpaceSkippingVector spacing{1.f, 1.f, 1.f};
        bool dynamic_params = false;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CTEMPTYSPACESKIPPING_CUDA_H
