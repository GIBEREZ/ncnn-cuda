// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SPECTROGRAM_CUDA_H
#define NCNN_SPECTROGRAM_CUDA_H

#include "spectrogram.h"

#if NCNN_CUDA
namespace ncnn {

    int spectrogram_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Spectrogram& params,
                         const CudaMat& window, const CudaMat& roots, bool bf16);

    class Spectrogram_cuda : public Spectrogram
    {
    public:
        Spectrogram_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

    private:
        CudaMat window_cuda;
        CudaMat roots_cuda;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_SPECTROGRAM_CUDA_H
