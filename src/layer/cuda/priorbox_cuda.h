// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PRIORBOX_CUDA_H
#define NCNN_PRIORBOX_CUDA_H

#include "priorbox.h"

#if NCNN_CUDA

namespace ncnn {

    int priorbox_cuda(const CudaMat& min_sizes,
                      const CudaMat& max_sizes,
                      const CudaMat& aspect_ratios,
                      CudaMat& output_blob,
                      int w,
                      int h,
                      int image_w,
                      int image_h,
                      float step_w,
                      float step_h,
                      float offset,
                      const float variances[4],
                      int flip,
                      int clip,
                      int center_mmdetection,
                      bool mxnet_style,
                      bool bf16);

    class PriorBox_cuda : public PriorBox
    {
    public:
        PriorBox_cuda();

        int load_param(const ParamDict& pd) override;

        using PriorBox::forward;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        CudaMat min_sizes_gpu;
        CudaMat max_sizes_gpu;
        CudaMat aspect_ratios_gpu;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_PRIORBOX_CUDA_H
