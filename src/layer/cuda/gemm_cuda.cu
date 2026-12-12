// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_cuda.h"

#if NCNN_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ncnn {
    static int gemm_cuda_check(cudaError_t status, const char* operation)
    {
        if (status == cudaSuccess)
            return 0;
        GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  %s: %s", operation, cudaGetErrorString(status));
        return -1;
    }

    static int gemm_cuda_check_blas(cublasStatus_t status, const char* operation)
    {
        if (status == CUBLAS_STATUS_SUCCESS)
            return 0;
        GEMM_CUDA_ERROR_LOG("  *  CUDA Gemm forward failed  %s: cuBLAS status %d", operation, (int)status);
        return -1;
    }

    // Keep separate cuBLAS state for each host thread and device. Both Net
    // and direct layer callers acquire it on first use.
    class GemmCudaBlas
    {
    public:
        ~GemmCudaBlas()
        {
            if (handles.empty())
                return;

            int original_device;
            if (cudaGetDevice(&original_device) != cudaSuccess)
                return;
            for (size_t i = 0; i < handles.size(); i++)
            {
                if (handles[i] && cudaSetDevice((int)i) == cudaSuccess)
                    cublasDestroy(handles[i]);
            }
            cudaSetDevice(original_device);
        }

        int get(cublasHandle_t& handle)
        {
            int device;
            int ret = gemm_cuda_check(cudaGetDevice(&device), "query current device");
            if (ret != 0)
                return ret;
            if ((size_t)device >= handles.size())
                handles.resize(device + 1, 0);

            if (!handles[device])
            {
                cublasHandle_t created = 0;
                ret = gemm_cuda_check_blas(cublasCreate(&created), "create cuBLAS handle");
                if (ret != 0)
                    return ret;
                ret = gemm_cuda_check_blas(cublasSetStream(created, cudaStreamLegacy), "set cuBLAS stream");
                if (ret != 0)
                {
                    cublasDestroy(created);
                    return ret;
                }
                handles[device] = created;
            }

            handle = handles[device];
            return 0;
        }

    private:
        std::vector<cublasHandle_t> handles;
    };

    static __device__ float gemm_cuda_bias(const float* C, int broadcast, int i, int j, int N)
    {
        if (broadcast == 1 || broadcast == 2)
            return C[i];
        if (broadcast == 3)
            return C[(size_t)i * N + j];
        if (broadcast == 4)
            return C[j];
        return C[0];
    }

    static __global__ void gemm_small_kernel(const float* A, const float* B, const float* C, float* output,
                                          int total, int width, int N, int K, int a_row, int a_inner,
                                          int b_col, int b_inner, int out_stride, bool trans_output,
                                          int broadcast, float alpha, float beta)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= total)
            return;

        const int row = index / width;
        const int col = index % width;
        const int i = trans_output ? col : row;
        const int j = trans_output ? row : col;
        const float* a = A + (size_t)i * a_row;
        const float* b = B + (size_t)j * b_col;
        float sum = broadcast >= 0 ? beta * gemm_cuda_bias(C, broadcast, i, j, N) : 0.f;
        for (int k = 0; k < K; k++)
            sum += a[(size_t)k * a_inner] * b[(size_t)k * b_inner];

        output[(size_t)row * out_stride + col] = alpha * sum;
    }

    static __global__ void gemm_epilogue_kernel(const float* C, float* output, int total, int width, int N,
                                              int stride, bool trans_output, int broadcast, float alpha, float beta)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= total)
            return;

        const int row = index / width;
        const int col = index % width;
        const int i = trans_output ? col : row;
        const int j = trans_output ? row : col;
        const size_t offset = (size_t)row * stride + col;
        float sum = output[offset];
        if (broadcast >= 0)
            sum += beta * gemm_cuda_bias(C, broadcast, i, j, N);
        output[offset] = alpha * sum;
    }

    int gemm_cuda(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                  int M, int N, int K, bool transA, bool transB, bool trans_output,
                  int broadcast_type_C, float alpha, float beta)
    {
        const int stride_A = A.dims == 3 ? (int)A.cstep : A.w;
        const int stride_B = B.dims == 3 ? (int)B.cstep : B.w;
        const int stride_out = output.dims == 3 ? (int)output.cstep : output.w;

        // For small products, a fused kernel avoids cuBLAS submission and
        // writes the requested output layout and bias in one pass.
        const int total = M * N;
        if (total <= 4096 && K <= 64)
        {
            const unsigned int threads = 128;
            const unsigned int blocks = ((unsigned int)total + threads - 1) / threads;
            gemm_small_kernel<<<blocks, threads, 0, cudaStreamLegacy>>>(
                static_cast<const float*>(A.gpu_data), static_cast<const float*>(B.gpu_data),
                static_cast<const float*>(C.gpu_data), static_cast<float*>(output.gpu_data),
                total, output.w, N, K, transA ? 1 : stride_A, transA ? stride_A : 1,
                transB ? stride_B : 1, transB ? 1 : stride_B, stride_out, trans_output,
                broadcast_type_C, alpha, beta);
            return gemm_cuda_check(cudaGetLastError(), "launch fused small GEMM");
        }

        static thread_local GemmCudaBlas blas;
        cublasHandle_t handle;
        const int ret = blas.get(handle);
        if (ret != 0)
            return ret;

        // cuBLAS may skip the product for zero alpha. Apply zero after
        // computing the sum so overflow and non-finite products propagate.
        const bool apply_epilogue = broadcast_type_C >= 0 || alpha == 0.f;
        const float product_scale = apply_epilogue ? 1.f : alpha;
        const float zero = 0.f;

        // cuBLAS sees each NCNN row as a column. A row-major result
        // uses B^T * A^T, while a transposed result uses A * B.
        const cublasOperation_t opA = transA != trans_output ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasOperation_t opB = transB != trans_output ? CUBLAS_OP_T : CUBLAS_OP_N;
        const cublasStatus_t status = cublasGemmEx(handle,
            trans_output ? opA : opB, trans_output ? opB : opA,
            trans_output ? M : N, trans_output ? N : M, K, &product_scale,
            trans_output ? A.gpu_data : B.gpu_data, CUDA_R_32F, trans_output ? stride_A : stride_B,
            trans_output ? B.gpu_data : A.gpu_data, CUDA_R_32F, trans_output ? stride_B : stride_A,
            &zero, output.gpu_data, CUDA_R_32F, stride_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (gemm_cuda_check_blas(status, "submit FP32 GEMM") != 0)
            return -1;
        if (gemm_cuda_check(cudaGetLastError(), "launch FP32 GEMM") != 0)
            return -1;

        if (apply_epilogue)
        {
            const unsigned int threads = 256;
            const unsigned int blocks = ((unsigned int)total + threads - 1) / threads;
            gemm_epilogue_kernel<<<blocks, threads, 0, cudaStreamLegacy>>>(
                static_cast<const float*>(C.gpu_data), static_cast<float*>(output.gpu_data), total, output.w, N,
                stride_out, trans_output, broadcast_type_C, alpha, beta);
            return gemm_cuda_check(cudaGetLastError(), "launch GEMM epilogue");
        }
        return 0;
    }
} // namespace ncnn

#endif // NCNN_CUDA
