// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CROP_CUDA_H
#define NCNN_CROP_CUDA_H

#include "crop.h"

#if NCNN_CUDA

namespace ncnn {

    int crop_cuda_read_params(const CudaMat& reference_blob, int required, int* param_data, CudaCompute& cmd, const Option& opt);
    int crop_cuda(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset, CudaCompute& cmd, const Option& opt);

    class Crop_cuda : public Crop
    {
    public:
        Crop_cuda();

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        int forward_crop(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset, int outw, int outh, int outd, int outc, CudaCompute& cmd, const Option& opt) const;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_CROP_CUDA_H
