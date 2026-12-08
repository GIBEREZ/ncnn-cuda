// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LAYERNORM_CUDA_H
#define NCNN_LAYERNORM_CUDA_H

#include "layernorm.h"

#if NCNN_CUDA
namespace ncnn {

    int layernorm_cuda_error(const char* path, const char* reason, int code = -1);

    class LayerNorm_cuda : public LayerNorm
    {
    public:
        LayerNorm_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::forward;
        int forward(const CudaMat& input, CudaMat& output, const Option& opt) const override;

        using LayerNorm::forward_inplace;
        int forward_inplace(CudaMat& bottom_top_blob, const Option& opt) const override;

    private:
        int run(const CudaMat& input, CudaMat& output, const Option& opt, bool inplace) const;
        int forward_cuda(CudaMat& bottom_top_blob, const Option& opt, const char* path) const;

        CudaMat gamma_data_cuda;
        CudaMat beta_data_cuda;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_LAYERNORM_CUDA_H
