// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_GEMM_CUDA_H
#define NCNN_GEMM_CUDA_H

#include "gemm.h"

#if NCNN_CUDA

namespace ncnn {

    // Selected path of the last Gemm submission on this host thread.
    const char* gemm_cuda_last_algorithm();

    // Dense FP32, FP16 and BF16.
    int gemm_cuda(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                  int M, int N, int K, bool transA, bool transB, bool trans_output,
                  int broadcast_type_C, float alpha, float beta, bool bf16, CudaCompute& cmd, const Option& opt);

    // NCNN quantized weights. The model format determines the scale layout.
#if NCNN_INT8
    int gemm_cuda_int8(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                       int M, int N, int K, bool transA, bool transB, bool trans_output,
                       int broadcast_type_C, float alpha, float beta, float B_scale, CudaCompute& cmd, const Option& opt);

    // Constant A supplies one FP32 quantization scale per logical row.
    int gemm_cuda_int8(const CudaMat& A, const CudaMat& B, const CudaMat& C, const CudaMat& A_scales, CudaMat& output,
                       int M, int N, int K, bool transA, bool transB, bool trans_output,
                       int broadcast_type_C, float alpha, float beta, float B_scale, CudaCompute& cmd, const Option& opt);
#endif // NCNN_INT8

#if NCNN_WEIGHT_QUANT
    struct GemmWeightQuantization
    {
        int bits;
        int block_size;
        int rotation;
        bool input_scale;
        bool w4a8;
    };

    int gemm_cuda_weight_quantized(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                                   const CudaMat& scales, const CudaMat& input_scales, const GemmWeightQuantization& quant,
                                   int M, int N, int K, bool transA, bool trans_output, int broadcast_type_C,
                                   float alpha, float beta, int quantize_term, CudaCompute& cmd, const Option& opt);
#endif // NCNN_WEIGHT_QUANT

    class Gemm_cuda : public Gemm
    {
    public:
        Gemm_cuda();
        int load_param(const ParamDict& pd) override;
        int load_model(const ModelBin& mb) override;
        int create_pipeline(const Option& opt) override;
        using Layer::upload_model;
        int upload_model(CudaTransfer& cmd, const Option& opt) override;

        using Layer::forward;
        int forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const override;
        int forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const override;

    private:
        enum Storage
        {
            Unprepared,
            WeightFP32,
            WeightFP16,
            WeightBF16,
            WeightINT8,
            WeightQuantized
        };

#if NCNN_INT8
        int load_model_int8(const ModelBin& mb);
#endif // NCNN_INT8
#if NCNN_WEIGHT_QUANT
        int load_weight_params(const ParamDict& pd);
        int load_weight_model(const ModelBin& mb);
        GemmWeightQuantization quant;
        Mat host_scales;
        Mat host_input_scales;
        CudaMat model_input_scales;
#endif // NCNN_WEIGHT_QUANT
#if NCNN_INT8 || NCNN_WEIGHT_QUANT
        CudaMat model_scales;
#endif
        static Storage pipeline_storage(const Option& opt);
        int multiply(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                     int M, int N, int K, int broadcast, CudaCompute& cmd, const Option& opt) const;
        int run(const CudaMat* inputs, size_t input_count, CudaMat& output, CudaCompute& cmd, const Option& opt) const;

        Storage weight_storage;
        CudaMat model_A;
        CudaMat model_B;
        CudaMat model_C;
    };

} // namespace ncnn

#endif // NCNN_CUDA
#endif // NCNN_GEMM_CUDA_H
