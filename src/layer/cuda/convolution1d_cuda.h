// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CONVOLUTION1D_CUDA_H
#define NCNN_CONVOLUTION1D_CUDA_H

#include "convolution1d.h"

#if NCNN_CUDA

namespace ncnn {

    class Convolution1D_cuda : public Convolution1D
    {
    public:
        Convolution1D_cuda();

        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Convolution1D::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        int convolution1d_cuda(
            const CudaMat& input_blob,
            const CudaMat& weight_blob,
            const CudaMat& bias_blob,
            int output_channels,
            int kernel_size,
            CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

        template<typename T>
        int convolution1d_typed(const CudaMat& input_blob, const CudaMat& weight_blob, const CudaMat& bias_blob,
                                int output_channels, int kernel_size, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

        CudaMat weight_blob;
        CudaMat bias_blob;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CONVOLUTION1D_CUDA_H
