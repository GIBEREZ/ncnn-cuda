// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GROUPNORM_CUDA_H
#define NCNN_GROUPNORM_CUDA_H

#include "groupnorm.h"

#if NCNN_CUDA
namespace ncnn {

    int groupnorm_cuda_error(const char* path, const char* reason, int code = -1);

    class GroupNorm_cuda : public GroupNorm
    {
    public:
        GroupNorm_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;

        using GroupNorm::forward_inplace;
        int forward_inplace(CudaMat& input_blob, const Option& opt) const override;

    private:
        int run(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt, bool inplace) const;
        int groupnorm_cuda_inplace(CudaMat& input_blob, const Option& opt, const char* path) const;

        CudaMat gamma_data_cuda;
        CudaMat beta_data_cuda;
    };

} // namespace ncnn
#endif // NCNN_CUDA

#endif // NCNN_GROUPNORM_CUDA_H
