// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GEMM_CUDA_H
#define NCNN_GEMM_CUDA_H

#include "gemm.h"

#if NCNN_CUDA

#if NCNN_STDIO && defined(NDEBUG)
#define GEMM_CUDA_ERROR_LOG(...)      \
    do                                \
    {                                 \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n");        \
    } while (0)
#else
#define GEMM_CUDA_ERROR_LOG(...) NCNN_LOGE(__VA_ARGS__)
#endif

namespace ncnn {

    int gemm_cuda(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                  int M, int N, int K, bool transA, bool transB, bool trans_output,
                  int broadcast_type_C, float alpha, float beta, const Option& opt);

    class Gemm_cuda : public Gemm
    {
    public:
        Gemm_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        int run(const CudaMat* inputs, size_t input_count, CudaMat& output, const Option& opt) const;

        CudaMat model_A;
        CudaMat model_B;
        CudaMat model_C;
    };

} // namespace ncnn

#endif // NCNN_CUDA
#endif // NCNN_GEMM_CUDA_H
