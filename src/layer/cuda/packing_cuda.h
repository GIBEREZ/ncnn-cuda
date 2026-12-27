// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PACKING_CUDA_H
#define NCNN_PACKING_CUDA_H

#include "packing.h"

#if NCNN_CUDA

namespace ncnn {

    int packing_cuda(const CudaMat& input_blob, CudaMat& output_blob, int in_elempack, int out_elempack, int type_from, int type_to, CudaCompute& cmd, const Option& opt);

    class Packing_cuda : public Packing
    {
    public:
        Packing_cuda();

        int load_param(const ParamDict& pd) override;

        using Packing::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_PACKING_CUDA_H
