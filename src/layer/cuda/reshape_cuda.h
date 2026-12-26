// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_RESHAPE_CUDA_H
#define NCNN_RESHAPE_CUDA_H

#include "reshape.h"

#if NCNN_CUDA

namespace ncnn {

    int reshape_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class Reshape_cuda : public Reshape
    {
    public:
        Reshape_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
        int reshape_cuda(const CudaMat& input_blob, CudaMat& output_blob, int rank, int outw, int outh, int outd, int outc, CudaCompute& cmd, const Option& opt) const;

    private:
        int forward_impl(const CudaMat* input_blobs, size_t input_count, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_RESHAPE_CUDA_H
