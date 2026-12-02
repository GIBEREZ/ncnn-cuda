// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_RESHAPE_H
#define NCNN_RESHAPE_H
#include "layer.h"
#include "expression.h"
#include "reshape.h"

namespace ncnn {
    class Reshape_cuda : public Reshape
    {
    public:
        Reshape_cuda();
        virtual int load_param(const ParamDict& pd);
        using Layer::forward;
        virtual int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const;
        virtual int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const;
        int forward_cuda(const CudaMat& input_blob, CudaMat& output_blob, int outw, int outh, int outd, int outc) const;
    };
}


#endif //NCNN_RESHAPE_H
