// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_INVERSESPECTROGRAM_CUDA_H
#define NCNN_INVERSESPECTROGRAM_CUDA_H

#include "inversespectrogram.h"

#if NCNN_CUDA
namespace ncnn {

    int inversespectrogram_cuda(const CudaMat& input_blob, CudaMat& output_blob,
                                const InverseSpectrogram& params, const CudaMat& window, const CudaMat& roots,
                                CudaCompute& cmd, const Option& opt);

    class InverseSpectrogram_cuda : public InverseSpectrogram
    {
    public:
        InverseSpectrogram_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        CudaMat window_cuda;
        CudaMat roots_cuda;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_INVERSESPECTROGRAM_CUDA_H
