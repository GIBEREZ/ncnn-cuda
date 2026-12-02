// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef LAYER_CONVOLUTION1D_CUDA_H
#define LAYER_CONVOLUTION1D_CUDA_H

#include "convolution1d.h"

#if NCNN_CUDA

namespace ncnn {

class Convolution1D_cuda : public Convolution1D
{
public:
    Convolution1D_cuda();
    ~Convolution1D_cuda() override;

    int load_param(const ParamDict& pd) override;
    int load_model(const ModelBin& mb) override;

    using Convolution1D::forward;
    int forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const override;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

private:
    int forward_cuda(
        const CudaMat& bottom_blob,
        const CudaMat& weight_blob,
        const CudaMat& bias_blob,
        int output_channels,
        int kernel_size,
        CudaMat& top_blob) const;

    CudaMat weight_blob;
    CudaMat bias_blob;
    mutable CudaMat workspace_blob;
    mutable void* cublas_handle;
};

} // namespace ncnn

#endif // NCNN_CUDA

#endif // LAYER_CONVOLUTION1D_CUDA_H
