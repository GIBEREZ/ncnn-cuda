// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_COPYTO_CUDA_H
#define NCNN_COPYTO_CUDA_H

#include "copyto.h"

#if NCNN_CUDA

namespace ncnn {

    int copyto_cuda(const CudaMat& input_blob, const CudaMat& source, CudaMat& output_blob, int x, int y, int z, int q, CudaCompute& cmd, const Option& opt);

    class CopyTo_cuda : public CopyTo
    {
    public:
        CopyTo_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_COPYTO_CUDA_H
