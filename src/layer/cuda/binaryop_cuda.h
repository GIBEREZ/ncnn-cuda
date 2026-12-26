// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_BINARYOP_CUDA_H
#define NCNN_BINARYOP_CUDA_H

#include "binaryop.h"

#if NCNN_CUDA
namespace ncnn {

    int binaryop_cuda(const CudaMat& a, const CudaMat& b, CudaMat& output_blob, int op_type, CudaCompute& cmd, const Option& opt);
    int binaryop_cuda(const CudaMat& input_blob, float b, CudaMat& output_blob, int op_type, CudaCompute& cmd, const Option& opt);
    int binaryop_cuda_inplace(CudaMat& input_blob, float b, int op_type, CudaCompute& cmd, const Option& opt);

    class BinaryOp_cuda : public Layer
    {
    public:
        BinaryOp_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward_inplace(std::vector<CudaMat>& input_blobs, CudaCompute& cmd, const Option& opt) const override;

    public:
        int op_type;
        int with_scalar;
        float b;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_BINARYOP_CUDA_H
