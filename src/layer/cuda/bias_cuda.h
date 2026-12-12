// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_BIAS_CUDA_H
#define NCNN_BIAS_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    class Bias_cuda : public Layer
    {
    public:
        Bias_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;
        int bias_cuda_inplace(CudaMat& input_blob) const;

    public:
        int bias_data_size;
        CudaMat bias_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_BIAS_CUDA_H
