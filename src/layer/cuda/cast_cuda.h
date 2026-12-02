// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CAST_H
#define NCNN_CAST_H
#include "layer.h"

namespace ncnn {
    class Cast_cuda : public Layer
    {
    public:
        Cast_cuda();
        virtual int load_param(const ParamDict& pd);
        using Layer::forward;
        virtual int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const;
        int Cast_cuda_forward(const CudaMat& input_blob, CudaMat& output_blob) const;
    public:
        // CUDA element type
        // 0 = auto
        // 1 = float32
        // 2 = half16
        // 3 = int8
        // 4 = CUDA Not 4, 4 Converted to 2
        int type_from;
        int type_to;
    };
}

#endif //NCNN_CAST_H
