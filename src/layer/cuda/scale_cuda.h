// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_SCALE_CUDA_H
#define NCNN_SCALE_CUDA_H

#include "platform.h"

#if NCNN_CUDA
#include "scale.h"

namespace ncnn {

int scale_cuda(CudaMat& bottom_top_blob, const CudaMat& scale_data, const CudaMat& bias_data);

class Scale_cuda : public Scale
{
public:
    Scale_cuda();

    int load_model(const ModelBin& mb) override;

    using Layer::forward_inplace;
    int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;
    int forward_inplace(std::vector<CudaMat>& bottom_top_blobs, const Option& opt) const override;

    CudaMat scale_data_gpu;
    CudaMat bias_data_gpu;
};

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_SCALE_CUDA_H
