// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GEMM_CUDA_H
#define NCNN_GEMM_CUDA_H

#include "gemm.h"

#if NCNN_CUDA

namespace ncnn {

    int gemm_cuda(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                  int M, int N, int K, bool transA, bool transB, bool trans_output,
                  int broadcast_type_C, float alpha, float beta, const Option& opt);

    class Gemm_cuda : public Gemm
    {
    public:
        Gemm_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int create_pipeline(const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const override;

    private:
        enum Storage { Unprepared, WeightFP32, WeightFP16, WeightBF16 };
        static Storage pipeline_storage(const Option& opt);
        int prepare_weights(Storage storage) const;
        int run(const CudaMat* inputs, size_t input_count, CudaMat& output, const Option& opt) const;

        mutable Mutex weight_mutex;
        mutable Storage weight_storage;
        mutable CudaMat model_A;
        mutable CudaMat model_B;
        CudaMat model_C;
    };

} // namespace ncnn

#endif // NCNN_CUDA
#endif // NCNN_GEMM_CUDA_H
