// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime_api.h>
#include <limits.h>

namespace ncnn {

    Gemm_cuda::Gemm_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Gemm_cuda::load_param(const ParamDict& pd)
    {
        one_blob_only = false;
        const int ret = Gemm::load_param(pd);
        if (ret != 0)
            return ret;

        if (quantize_term || (output_elemtype != 0 && output_elemtype != 1))
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm load_param failed: quantize_term=%d output_elemtype=%d require unsupported precision", quantize_term, output_elemtype);
            return -1;
        }

        if ((constantA && (constantM <= 0 || constantK <= 0 || constantM > INT_MAX / constantK))
            || (constantB && (constantN <= 0 || constantK <= 0 || constantN > INT_MAX / constantK))
            || (constantC && (constant_broadcast_type_C < -1 || constant_broadcast_type_C > 4))
            || (constantC && (constant_broadcast_type_C == 1 || constant_broadcast_type_C == 2) && constantM <= 0)
            || (constantC && constant_broadcast_type_C == 3 && (constantM <= 0 || constantN <= 0 || constantM > INT_MAX / constantN))
            || (constantC && constant_broadcast_type_C == 4 && constantN <= 0))
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm load_param failed: invalid constant shapes or C broadcast type");
            return -1;
        }
        return 0;
    }

    static int gemm_cuda_upload(const Mat& host, CudaMat& device, const char* operand)
    {
        if (host.empty() || host.elemsize != sizeof(float) || host.elempack != 1)
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm load_model failed: expected FP32 weights for %s", operand);
            return -1;
        }

        device.create_like(host);
        if (device.empty())
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm load_model failed: %s allocation failed", operand);
            return -100;
        }

        // ModelBin can return a view into the model file with no trailing
        // padding. Copy the matrix data up to its actual end.
        const size_t bytes = (size_t)host.w * host.h * sizeof(float);
        const cudaError_t status = cudaMemcpy(device.gpu_data, host.data, bytes, cudaMemcpyHostToDevice);
        if (status != cudaSuccess)
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm load_model failed: copy %s: %s", operand, cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

    int Gemm_cuda::load_model(const ModelBin& mb)
    {
        int ret = Gemm::load_model(mb);
        if (ret != 0)
            return ret;

        CudaMat A;
        CudaMat B;
        CudaMat C;
        if (constantA)
            ret = gemm_cuda_upload(A_data, A, "A");
        if (ret == 0 && constantB)
            ret = gemm_cuda_upload(B_data, B, "B");
        if (ret == 0 && constantC && constant_broadcast_type_C != -1)
            ret = gemm_cuda_upload(C_data, C, "C");

        A_data.release();
        B_data.release();
        C_data.release();
        if (ret != 0)
            return ret;

        model_A = A;
        model_B = B;
        model_C = C;
        return 0;
    }

    static bool gemm_cuda_valid_matrix(const CudaMat& matrix, size_t elemsize)
    {
        return !matrix.empty() && matrix.gpu_data && matrix.elemsize == elemsize;
    }

    static int gemm_cuda_dynamic_broadcast(const CudaMat& C, int M, int N)
    {
        if (C.dims == 1)
        {
            // The N vector takes precedence for square outputs.
            if (C.w == N)
                return 4;
            if (C.w == M)
                return 1;
        }
        if (C.dims == 2)
        {
            if (C.w == N && C.h == 1)
                return 4;
            if (C.w == N && C.h == M)
                return 3;
            if (C.w == 1 && C.h == M)
                return 2;
        }
        return 0;
    }

    int Gemm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        return run(&input_blob, 1, output_blob, opt);
    }

    int Gemm_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        if (output_blobs.empty())
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  no output slot");
            return -1;
        }
        return run(input_blobs.data(), input_blobs.size(), output_blobs[0], opt);
    }

    int Gemm_cuda::run(const CudaMat* inputs, size_t input_count, CudaMat& output, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Gemm forward  alpha=%.6f beta=%.6f transA=%d transB=%d constantA=%d constantB=%d constantC=%d broadcastC=%d output_N1M=%d output_transpose=%d",
                  alpha, beta, transA, transB, constantA, constantB, constantC,
                  constant_broadcast_type_C, output_N1M, output_transpose);

        const size_t required_inputs = (size_t)!constantA + !constantB;
        if (input_count < required_inputs)
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  expected %zu matrix inputs, received %zu", required_inputs, input_count);
            return -1;
        }

        const CudaMat& A = constantA ? model_A : inputs[0];
        const CudaMat& B = constantB ? model_B : inputs[!constantA];
        // Stored model matrices stay FP32. Dynamic operands share the input precision.
        const bool has_dynamic = required_inputs || (!constantC && input_count == 1 && !inputs[0].empty());
        const size_t elemsize = has_dynamic ? inputs[0].elemsize : sizeof(float);
        if ((elemsize != 4u && (elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
            || !gemm_cuda_valid_matrix(A, constantA ? 4u : elemsize)
            || !gemm_cuda_valid_matrix(B, constantB ? 4u : elemsize))
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  empty matrices or incompatible input storage");
            return -1;
        }

        const int a_rows = A.dims == 3 ? A.c : A.h;
        const int b_rows = B.dims == 3 ? B.c : B.h;
        const int M = transA ? A.w : a_rows;
        const int N = transB ? b_rows : B.w;
        const int K = transA ? a_rows : A.w;
        const int bK = transB ? B.w : b_rows;
        if (K != bK)
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  incompatible K dimensions A=%d B=%d", K, bK);
            return -1;
        }

        const CudaMat empty;
        const CudaMat& C = constantC ? model_C : input_count == required_inputs + 1 ? inputs[required_inputs]
                                                                                    : empty;
        const int broadcast = constantC ? constant_broadcast_type_C : C.empty() ? -1
                                                                                : gemm_cuda_dynamic_broadcast(C, M, N);
        if (broadcast >= 0 && (!gemm_cuda_valid_matrix(C, constantC ? 4u : elemsize) || (broadcast == 1 && C.w < M) || (broadcast == 2 && C.h < M) || (broadcast == 3 && (C.w != N || C.h < M)) || (broadcast == 4 && C.w < N)))
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  invalid C for broadcast=%d M=%d N=%d", broadcast, M, N);
            return -1;
        }

        const int width = output_transpose ? M : N;
        const int rows = output_transpose ? N : M;
        const int height = output_N1M ? 1 : rows;
        const int channels = output_N1M ? rows : 1;
        const size_t out_elemsize = output_elemtype == 1 ? 4u : elemsize;
        CudaMat result;
        if (gemm_cuda_valid_matrix(output, out_elemsize) && output.allocator == opt.blob_cudaallocator && output.w == width && output.h == height && output.d == 1
            && output.c == channels && output.dims == (output_N1M ? 3 : 2)
            && output.refcount && NCNN_XADD(output.refcount, 0) == 1
            && output.gpu_data != A.gpu_data && output.gpu_data != B.gpu_data && output.gpu_data != C.gpu_data)
        {
            result = output;
        }
        else if (output_N1M)
        {
            result.create(width, 1, rows, out_elemsize, opt.blob_cudaallocator);
        }
        else
        {
            result.create(width, rows, out_elemsize, opt.blob_cudaallocator);
        }
        if (result.empty())
        {
            GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  output allocation failed for M=%d N=%d", M, N);
            return -100;
        }

        const int ret = gemm_cuda(A, B, C, result, M, N, K, transA, transB, output_transpose,
                                  broadcast, alpha, beta, opt);
        if (ret != 0)
            return ret;

        output = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output.w, output.h, output.d, output.c, output.dims);
        NCNN_LOGE("  *  CUDA Gemm forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
