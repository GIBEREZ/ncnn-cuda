// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_MATMUL_CUDA_H
#define NCNN_MATMUL_CUDA_H

#include "matmul.h"

#if NCNN_CUDA

#if NCNN_STDIO && defined(NDEBUG)
#define MATMUL_CUDA_ERROR(...)        \
    do                                \
    {                                 \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n");        \
    } while (0)
#else
#define MATMUL_CUDA_ERROR(...) NCNN_LOGE(__VA_ARGS__)
#endif

namespace ncnn {

    enum class MatMulCudaOperation
    {
        FP32,
        FP16,
        BF16
    };

    // Multiplication type for the current CUDA device. Accumulation is always FP32.
    NCNN_EXPORT int matmul_cuda_operation(size_t elemsize, const Option& opt, MatMulCudaOperation& operation);

    int matmul_cuda(const CudaMat& A, const CudaMat& B, CudaMat& output_blob, int N, int depth, int channels, bool transB, const Option& opt);

    class MatMul_cuda : public MatMul
    {
    public:
        MatMul_cuda();

        using Layer::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_MATMUL_CUDA_H
