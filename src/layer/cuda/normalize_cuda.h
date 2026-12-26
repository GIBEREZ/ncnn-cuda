// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_NORMALIZE_CUDA_H
#define NCNN_NORMALIZE_CUDA_H

#include "normalize.h"

#if NCNN_CUDA

namespace ncnn {

    class Normalize_cuda : public Normalize
    {
    public:
        Normalize_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Normalize::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        int normalize_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const;

        template<class T>
        int normalize_cuda_launch(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const;

        CudaMat scale_data_cuda;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_NORMALIZE_CUDA_H
