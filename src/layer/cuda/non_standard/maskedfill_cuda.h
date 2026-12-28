// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MASKEDFILL_CUDA_H
#define NCNN_MASKEDFILL_CUDA_H

#include "layer.h"

#if NCNN_CUDA

namespace ncnn {

    int maskedfill_cuda(const CudaMat& data, const CudaMat& mask, CudaMat& output_blob, unsigned int fill_bits, CudaCompute& cmd, const Option& opt);

    // Inputs [data, mask] broadcast from the trailing axis. Nonzero mask entries
    // select parameter 0, stored in the same format as the data.
    class MaskedFill_cuda : public Layer
    {
    public:
        MaskedFill_cuda();

        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

        float value;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_MASKEDFILL_CUDA_H
