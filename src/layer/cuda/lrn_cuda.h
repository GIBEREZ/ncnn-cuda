// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LRN_CUDA_H
#define NCNN_LRN_CUDA_H

#include "lrn.h"

#if NCNN_CUDA

#if NCNN_STDIO && defined(NDEBUG)
#define LRN_CUDA_ERROR_LOG(...)       \
    do                                \
    {                                 \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n");        \
    } while (0)
#else
#define LRN_CUDA_ERROR_LOG(...) NCNN_LOGE(__VA_ARGS__)
#endif

namespace ncnn {

    int lrn_cuda(const CudaMat& input_blob, CudaMat& output_blob,
                 int region_type, int local_size, float alpha, float beta, float bias, const char* path, const Option& opt);

    class LRN_cuda : public LRN
    {
    public:
        LRN_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_LRN_CUDA_H
