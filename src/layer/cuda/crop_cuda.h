// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CROP_CUDA_H
#define NCNN_CROP_CUDA_H

#include "crop.h"

#if NCNN_CUDA

#if NCNN_STDIO && defined(NDEBUG)
#define NCNN_CROP_CUDA_LOG_ERROR(...) \
    do                                \
    {                                 \
        fprintf(stderr, __VA_ARGS__); \
        fputc('\n', stderr);          \
    } while (0)
#else
#define NCNN_CROP_CUDA_LOG_ERROR(...) NCNN_LOGE(__VA_ARGS__)
#endif

namespace ncnn {

    int crop_cuda(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset);

    class Crop_cuda : public Crop
    {
    public:
        Crop_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        int forward_crop(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset, int outw, int outh, int outd, int outc, CudaAllocator* allocator) const;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CROP_CUDA_H
