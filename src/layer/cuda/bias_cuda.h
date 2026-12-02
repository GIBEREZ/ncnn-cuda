// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_BIAS_H
#define NCNN_BIAS_H

#include "layer.h"

namespace ncnn {
    class Bias_cuda : public Layer
    {
    public:
        Bias_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        using Layer::forward_inplace;
        int forward_inplace(CudaMat& output_blob, const Option& opt) const override;
        int Bias_cuda_forward_inplace(CudaMat& input_blob) const;
    public:
        int bias_data_size;
        CudaMat bias_blob;
    };
}

#endif //NCNN_BIAS_H
