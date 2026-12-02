// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PADDING_CUDA_H
#define NCNN_PADDING_CUDA_H
#include "layer.h"

namespace ncnn {
    class Padding_cuda : public Layer
    {
    public:
        Padding_cuda();
        virtual int upload_model(const Option& opt);
        using Layer::forward;
        virtual int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const;
    };
}


#endif //NCNN_PADDING_CUDA_H
