// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SDPA_CUDA_H
#define NCNN_SDPA_CUDA_H

#include "sdpa.h"

#if NCNN_CUDA

#include <mutex>

namespace ncnn {

    void sdpa_cuda_destroy_cublas(void* cublas_handle);
    // Selected path of the last SDPA submission on this host thread.
    const char* sdpa_cuda_last_algorithm();

    class SDPA_cuda : public SDPA
    {
    public:
        SDPA_cuda();
        ~SDPA_cuda() override;

        int load_param(const ParamDict& pd) override;

        using SDPA::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        int sdpa_cuda(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const;
        static int create_or_grow_cuda_cache(const CudaMat& cache, CudaMat& new_cache, int new_seqlen,
                                             int num_kv_heads, int head_dim, size_t elemsize, const Option& opt);

        mutable std::mutex submission_mutex;
        mutable CudaMat workspace_cuda;
        mutable void* cublas_handle_cuda;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SDPA_CUDA_H
