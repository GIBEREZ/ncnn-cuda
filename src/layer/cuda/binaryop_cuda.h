// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_BINARYOP_CUDA_H
#define NCNN_BINARYOP_CUDA_H

#include "layer.h"

namespace ncnn {

enum OperationType
{
    Operation_ADD = 0,
    Operation_SUB = 1,
    Operation_MUL = 2,
    Operation_DIV = 3,
    Operation_MAX = 4,
    Operation_MIN = 5,
    Operation_POW = 6,
    Operation_RSUB = 7,
    Operation_RDIV = 8,
    Operation_RPOW = 9,
    Operation_ATAN2 = 10,
    Operation_RATAN2 = 11
};

class BinaryOp_cuda : public Layer
{
public:
    BinaryOp_cuda();

    int load_param(const ParamDict& pd) override;

    using Layer::forward;
    int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

    using Layer::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;
    int forward_inplace(std::vector<CudaMat>& bottom_top_blobs, const Option& opt) const override;

    int binaryop_add_cuda(const CudaMat& a, const CudaMat& b, CudaMat& top_blob) const;
    int binaryop_add_scalar_cuda(CudaMat& bottom_top_blob, float b) const;

public:
    int op_type;
    int with_scalar;
    float b;
};

} // namespace ncnn

#endif //NCNN_BINARYOP_CUDA_H
