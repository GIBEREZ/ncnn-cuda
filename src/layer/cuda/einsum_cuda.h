// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_EINSUM_CUDA_H
#define NCNN_EINSUM_CUDA_H

#include "einsum.h"

#if NCNN_CUDA
namespace ncnn {

    struct EinsumCudaOperand
    {
        const void* data;
        int stride[16];
    };

    struct EinsumCudaShape
    {
        int extent[16];
        int outputs;
        int dimensions;
    };

    int einsum_cuda(const std::vector<EinsumCudaOperand>& operands, const EinsumCudaShape& shape,
                    CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class Einsum_cuda : public Einsum
    {
    public:
        Einsum_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
                    CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_EINSUM_CUDA_H
