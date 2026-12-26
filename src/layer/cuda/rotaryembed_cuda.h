// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_ROTARYEMBED_CUDA_H
#define NCNN_ROTARYEMBED_CUDA_H

#include "rotaryembed.h"

#if NCNN_CUDA

namespace ncnn {

    class RMSNorm_cuda;

    int rotaryembed_cuda(const CudaMat& input_blob, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& output_blob, int interleaved, CudaCompute& cmd, const Option& opt);
    int rotaryembed_rmsnorm_cuda(const CudaMat& input_blob, const CudaMat& gamma, float eps, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& output_blob, CudaCompute& cmd, const Option& opt);

    class RotaryEmbed_cuda : public RotaryEmbed
    {
    public:
        RotaryEmbed_cuda();

        using RotaryEmbed::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

        // For executors matching RMSNorm -> Permute(2) -> Slice -> RotaryEmbed -> Concat.
        // Both caches span exactly the rotated prefix. The suffix is normalized only.
        int forward_rmsnorm_permute(const RMSNorm_cuda& norm, const CudaMat& input_blob, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_ROTARYEMBED_CUDA_H
