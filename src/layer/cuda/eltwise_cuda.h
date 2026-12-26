// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ELTWISE_CUDA_H
#define NCNN_ELTWISE_CUDA_H

#include "eltwise.h"

#if NCNN_CUDA
namespace ncnn {

    int eltwise_cuda(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, int op_type, const Mat& coeffs, CudaCompute& cmd, const Option& opt);

    class Eltwise_cuda : public Eltwise
    {
    public:
        Eltwise_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_ELTWISE_CUDA_H
