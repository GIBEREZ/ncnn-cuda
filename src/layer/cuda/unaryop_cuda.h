// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_UNARYOP_CUDA_H
#define NCNN_UNARYOP_CUDA_H

#include "platform.h"

#if NCNN_CUDA
#include "unaryop.h"

namespace ncnn {

    int unaryop_cuda(const CudaMat& input_blob, CudaMat& output_blob, int op_type, CudaCompute& cmd, const Option& opt);
    int unaryop_cuda_inplace(CudaMat& input_blob, int op_type, CudaCompute& cmd, const Option& opt);

    class UnaryOp_cuda : public UnaryOp
    {
    public:
        UnaryOp_cuda();

        using UnaryOp::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using UnaryOp::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward_inplace(std::vector<CudaMat>& input_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_UNARYOP_CUDA_H
