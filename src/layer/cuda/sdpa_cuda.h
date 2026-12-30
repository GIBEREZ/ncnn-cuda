// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SDPA_CUDA_H
#define NCNN_SDPA_CUDA_H

#include "../sdpa.h"

#if NCNN_CUDA

namespace ncnn {

    // Selected path of the last SDPA submission on this host thread.
    const char* sdpa_cuda_last_algorithm();

    class SDPA_cuda : public SDPA
    {
    public:
        SDPA_cuda();

        int load_param(const ParamDict& pd) override;

        using SDPA::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        int sdpa_cuda(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const;
        static int create_or_grow_cuda_cache(const CudaMat& cache, CudaMat& new_cache, int new_seqlen,
                                             int num_kv_heads, int head_dim, size_t elemsize, const Option& opt);
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SDPA_CUDA_H
