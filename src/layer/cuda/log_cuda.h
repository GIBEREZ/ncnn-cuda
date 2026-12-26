// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_LOG_CUDA_H
#define NCNN_LOG_CUDA_H

#include "log.h"

#if NCNN_CUDA

namespace ncnn {

    int log_cuda(const CudaMat& input_blob, CudaMat& output_blob, float scale, float shift, float log_base_inv, CudaCompute& cmd, const Option& opt);
    int log_cuda_inplace(CudaMat& input_blob, float scale, float shift, float log_base_inv, CudaCompute& cmd, const Option& opt);

    class Log_cuda : public Log
    {
    public:
        Log_cuda();
        int load_param(const ParamDict& pd) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using Layer::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

    private:
        float log_base_inv;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_LOG_CUDA_H
