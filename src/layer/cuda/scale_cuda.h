// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SCALE_CUDA_H
#define NCNN_SCALE_CUDA_H

#include "platform.h"

#if NCNN_CUDA
#include "scale.h"

namespace ncnn {

    int scale_cuda_inplace(CudaMat& input_blob, const CudaMat& scale_data, const CudaMat& bias_data, const Option& opt);

    class Scale_cuda : public Scale
    {
    public:
        Scale_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;
        int forward_inplace(std::vector<CudaMat>& input_blobs, const Option& opt) const override;

        CudaMat scale_data_gpu;
        CudaMat bias_data_gpu;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SCALE_CUDA_H
