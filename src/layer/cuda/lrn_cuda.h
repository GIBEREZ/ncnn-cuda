// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LRN_CUDA_H
#define NCNN_LRN_CUDA_H

#include "lrn.h"

#if NCNN_CUDA

namespace ncnn {

    int lrn_cuda(const CudaMat& input_blob, CudaMat& output_blob,
                 int region_type, int local_size, float alpha, float beta, float bias, const char* path, CudaCompute& cmd, const Option& opt);

    class LRN_cuda : public LRN
    {
    public:
        LRN_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_LRN_CUDA_H
