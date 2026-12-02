// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SLICE_CUDA_H
#define NCNN_SLICE_CUDA_H

#include "slice.h"

#if NCNN_CUDA

#include <memory>
#include <mutex>
#include <vector>

namespace ncnn {

class Slice_cuda : public Slice
{
public:
    Slice_cuda();

    using Slice::forward;
    int forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const override;

private:
    mutable std::mutex output_cache_lock;
    mutable std::vector<std::unique_ptr<CudaMat> > output_cache;
};

int slice_cuda_copy_generic(const CudaMat& bottom_blob, CudaMat& top_blob, int dims, int axis, int offset);

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SLICE_CUDA_H
