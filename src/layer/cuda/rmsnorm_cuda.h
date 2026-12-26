// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_RMSNORM_CUDA_H
#define NCNN_RMSNORM_CUDA_H

#include "rmsnorm.h"

#if NCNN_CUDA

namespace ncnn {

    int rmsnorm_cuda_error(const char* path, const char* reason, int code = -1);

    class RMSNorm_cuda : public RMSNorm
    {
    public:
        RMSNorm_cuda();

        int load_model(const ModelBin& mb) override;

        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;

        using RMSNorm::forward_inplace;
        int forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const override;

        const CudaMat& gamma_cuda() const { return gamma_data_cuda; }

        // Optional graph fusion. selector * table + bias has two contiguous
        // [shift, scale, gate] triples, one for each residual branch.
        int forward_adaln(const CudaMat& input_blob, const CudaMat& selector, const CudaMat& table, const CudaMat& bias,
                          int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;
        int forward_adaln_residual(const CudaMat& input_blob, const CudaMat& residual, const CudaMat& selector,
                                   const CudaMat& table, const CudaMat& bias, int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

    private:
        int run_adaln(const CudaMat& input_blob, const CudaMat* residual, const CudaMat& selector, const CudaMat& table,
                      const CudaMat& bias, int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;
        int rmsnorm_adaln_cuda(const CudaMat& input_blob, const CudaMat* residual, const CudaMat& selector, const CudaMat& table,
                               const CudaMat& bias, int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const;

        int run(const CudaMat& input_blob, CudaMat& output_blob, bool inplace, CudaCompute& cmd, const Option& opt) const;
        int rmsnorm_cuda(const CudaMat& source, CudaMat& input_blob, const char* path, CudaCompute& cmd, const Option& opt) const;

        CudaMat gamma_data_cuda;
    };

} // namespace ncnn

#endif // NCNN_CUDA

#endif // NCNN_RMSNORM_CUDA_H
