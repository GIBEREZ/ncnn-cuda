// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SHUFFLECHANNEL_CUDA_H
#define NCNN_SHUFFLECHANNEL_CUDA_H

#include "shufflechannel.h"

#if NCNN_CUDA

namespace ncnn {

    int shufflechannel_cuda(const CudaMat& input_blob, CudaMat& output_blob, int group, int reverse, CudaCompute& cmd, const Option& opt);

    class ShuffleChannel_cuda : public ShuffleChannel
    {
    public:
        ShuffleChannel_cuda();

        using ShuffleChannel::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SHUFFLECHANNEL_CUDA_H
