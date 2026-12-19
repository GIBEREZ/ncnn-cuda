// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <float.h>
#include <limits.h>
#include <mutex>
#include <stdint.h>
#include <stdlib.h>

#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>

namespace ncnn {

    static thread_local const char* gemm_algorithm = "none";

    const char* gemm_cuda_last_algorithm()
    {
        return gemm_algorithm;
    }

    // Storage only. Match NCNN BF16 rounding, including halfway values.
    template<bool bf16>
    struct GemmStorage16
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        }

        __device__ void operator=(float value)
        {
            if (!bf16)
            {
                bits = __half_as_ushort(__float2half_rn(value));
                return;
            }
            // Rounding the payload of a NaN can wrap to negative zero.
            const unsigned int raw = __float_as_uint(value);
            bits = (raw & 0x7fffffffu) > 0x7f800000u ? (unsigned short)((raw >> 16) | 0x40u)
                                                      : (unsigned short)((raw + 0x8000u) >> 16);
        }
    };

    static int gemm_cuda_check(cudaError_t status, const char* operation)
    {
        if (status == cudaSuccess)
            return 0;
        NCNN_LOGE("  *  CUDA Gemm forward failed  %s: %s", operation, cudaGetErrorString(status));
        return -1;
    }

    static int gemm_cuda_check_blas(cublasStatus_t status, const char* operation)
    {
        if (status == CUBLAS_STATUS_SUCCESS)
            return 0;
        NCNN_LOGE("  *  CUDA Gemm forward failed  %s: cuBLAS status %d", operation, (int)status);
        return -1;
    }

    // Keep separate cuBLAS state for each host thread and device. Both Net
    // and direct layer callers acquire it on first use.
    class GemmCudaBlas
    {
    public:
        ~GemmCudaBlas()
        {
            if (handles.empty() && lt_handles.empty())
                return;

            int original_device;
            if (cudaGetDevice(&original_device) != cudaSuccess)
                return;
            for (size_t i = 0; i < handles.size(); i++)
            {
                if (handles[i] && cudaSetDevice((int)i) == cudaSuccess)
                    cublasDestroy(handles[i]);
            }
            for (size_t i = 0; i < lt_handles.size(); i++)
            {
                if (lt_handles[i] && cudaSetDevice((int)i) == cudaSuccess)
                    cublasLtDestroy(lt_handles[i]);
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
                if (ret == 0)
                    ret = gemm_cuda_check_blas(cublasSetMathMode(created, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION), "require full precision reduction");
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

        int get_lt(int device, cublasLtHandle_t& handle)
        {
            if ((size_t)device >= lt_handles.size())
                lt_handles.resize(device + 1, 0);
            if (!lt_handles[device] && gemm_cuda_check_blas(cublasLtCreate(&lt_handles[device]), "create cuBLASLt handle"))
                return -1;

            handle = lt_handles[device];
            return 0;
        }

    private:
        std::vector<cublasHandle_t> handles;
        std::vector<cublasLtHandle_t> lt_handles;
    };

    static thread_local GemmCudaBlas gemm_blas;

    static int gemm_cuda_handle(cublasHandle_t& handle)
    {
        return gemm_blas.get(handle);
    }

    template<typename CPtr>
    static __device__ float gemm_cuda_bias(CPtr C, int broadcast, int i, int j, int N)
    {
        if (broadcast == 1 || broadcast == 2)
            return C[i];
        if (broadcast == 3)
            return C[(size_t)i * N + j];
        if (broadcast == 4)
            return C[j];
        return C[0];
    }

    // A and transposed B both expose contiguous rows. Short dot products
    // fit in a warp without staging either matrix in shared memory.
    template<typename T>
    static __global__ void gemm_short_dot_kernel(const void* A, const void* B, void* output, int N, int K, float alpha)
    {
        const int i = blockIdx.y;
        const int j = blockIdx.x * 4 + threadIdx.y;
        if (j >= N)
            return;

        const int lane = threadIdx.x;
        float sum = 0.f;
        if (lane < K)
            sum = (float)static_cast<const T*>(A)[i * K + lane] * (float)static_cast<const T*>(B)[j * K + lane];
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0)
            static_cast<T*>(output)[i * N + j] = alpha * sum;
    }

    // For one query, parallelize the reduction over the contiguous rows of
    // A and B. This keeps each block working on a single output column.
    template<typename T>
    static __global__ void gemm_matvec_bias_kernel(const ushort4* A, const ushort4* B, const float* C,
                                                   void* output, bool fp32_output, int vectors)
    {
        const int j = blockIdx.x;
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const ushort4* row = B + (size_t)j * vectors;
        float sum = 0.f;
        for (int k = tid; k < vectors; k += blockDim.x)
        {
            const ushort4 a = A[k];
            const ushort4 b = row[k];
            sum += (float)T{a.x} * (float)T{b.x};
            sum += (float)T{a.y} * (float)T{b.y};
            sum += (float)T{a.z} * (float)T{b.z};
            sum += (float)T{a.w} * (float)T{b.w};
        }
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);

        // A single warp covers short rows. For longer rows, combine four
        // warp sums and apply the column bias once before output rounding.
        if (blockDim.x == 128)
        {
            __shared__ float partial[4];
            if (lane == 0)
                partial[tid / 32] = sum;
            __syncthreads();
            if (tid == 0)
                sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        }
        if (tid == 0)
        {
            const float value = sum + C[j];
            if (fp32_output)
                static_cast<float*>(output)[j] = value;
            else
                static_cast<T*>(output)[j] = value;
        }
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

    template<typename T>
    struct GemmOperand
    {
        const void* data;
        bool narrow;

        __device__ __forceinline__ float operator[](size_t index) const
        {
            return narrow ? (float)static_cast<const T*>(data)[index] : static_cast<const float*>(data)[index];
        }
    };

    // Each thread accumulates a square of FP32 outputs. Stage A and B in
    // their contiguous directions, including transposed and padded matrices.
    template<int R, typename T>
    static __global__ void gemm_narrow_kernel(GemmOperand<T> A, GemmOperand<T> B, GemmOperand<T> C,
                                              void* output, bool fp32_output, int M, int N, int K, int tiles_n,
                                              int stride_A, int stride_B, int stride_out, bool transA, bool transB,
                                              bool trans_output, int broadcast, float alpha, float beta)
    {
        const int tile = 16 * R;
        __shared__ float a[16][tile + 1];
        __shared__ float b[16][tile + 1];
        const int x = threadIdx.x;
        const int y = threadIdx.y;
        const int row = (blockIdx.x / tiles_n) * tile;
        const int col = (blockIdx.x % tiles_n) * tile;
        float sum[R][R] = {};
        if (broadcast >= 0)
        {
            #pragma unroll
            for (int r = 0; r < R; r++)
            {
                const int i = row + y + 16 * r;
                #pragma unroll
                for (int s = 0; s < R; s++)
                {
                    const int j = col + x + 16 * s;
                    if (i < M && j < N)
                        sum[r][s] = beta * gemm_cuda_bias(C, broadcast, i, j, N);
                }
            }
        }

        for (int base = 0; base < K; base += 16)
        {
            const int ka = transA ? y : x;
            const int kb = transB ? x : y;
            #pragma unroll
            for (int t = 0; t < R; t++)
            {
                const int ai = (transA ? x : y) + 16 * t;
                const int bj = (transB ? y : x) + 16 * t;
                const int i = row + ai;
                const int j = col + bj;
                const int k_a = base + ka;
                const int k_b = base + kb;
                const size_t ia = transA ? (size_t)k_a * stride_A + i : (size_t)i * stride_A + k_a;
                const size_t ib = transB ? (size_t)j * stride_B + k_b : (size_t)k_b * stride_B + j;
                a[ka][ai] = i < M && k_a < K ? A[ia] : 0.f;
                b[kb][bj] = j < N && k_b < K ? B[ib] : 0.f;
            }
            __syncthreads();

            #pragma unroll
            for (int k = 0; k < 16; k++)
            {
                #pragma unroll
                for (int r = 0; r < R; r++)
                {
                    #pragma unroll
                    for (int s = 0; s < R; s++)
                        sum[r][s] += a[k][y + 16 * r] * b[k][x + 16 * s];
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < R; r++)
        {
            const int i = row + y + 16 * r;
            #pragma unroll
            for (int s = 0; s < R; s++)
            {
                const int j = col + x + 16 * s;
                if (i < M && j < N)
                {
                    const size_t offset = trans_output ? (size_t)j * stride_out + i : (size_t)i * stride_out + j;
                    const float value = alpha * sum[r][s];
                    if (fp32_output)
                        static_cast<float*>(output)[offset] = value;
                    else
                        static_cast<T*>(output)[offset] = value;
                }
            }
        }
    }

    template<typename T>
    static int launch_gemm_narrow(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                                  int M, int N, int K, int stride_A, int stride_B, int stride_out, bool transA,
                                  bool transB, bool trans_output, int broadcast, float alpha, float beta)
    {
        const GemmOperand<T> a = {A.gpu_data, A.elemsize == 2u};
        const GemmOperand<T> b = {B.gpu_data, B.elemsize == 2u};
        const GemmOperand<T> c = {C.gpu_data, C.elemsize == 2u};
        const dim3 threads_per_block(16, 16);
        const bool small = M <= 16 || N <= 16 || M * N <= 4096;
        const int tile = small ? 16 : 64;
        const int tiles_n = (N - 1) / tile + 1;
        const int blocks_per_grid = tiles_n * ((M - 1) / tile + 1);
        if (small)
            gemm_narrow_kernel<1><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                a, b, c, output.gpu_data, output.elemsize == 4u, M, N, K, tiles_n, stride_A, stride_B,
                stride_out, transA, transB, trans_output, broadcast, alpha, beta);
        else
            gemm_narrow_kernel<4><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                a, b, c, output.gpu_data, output.elemsize == 4u, M, N, K, tiles_n, stride_A, stride_B,
                stride_out, transA, transB, trans_output, broadcast, alpha, beta);
        return gemm_cuda_check(cudaGetLastError(), "launch FP32-accumulating 16-bit GEMM");
    }

    static int gemm_cuda_fp32(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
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
            const unsigned int threads_per_block = 128;
            const unsigned int blocks_per_grid = ((unsigned int)total + threads_per_block - 1) / threads_per_block;
            gemm_small_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                static_cast<const float*>(A.gpu_data), static_cast<const float*>(B.gpu_data),
                static_cast<const float*>(C.gpu_data), static_cast<float*>(output.gpu_data),
                total, output.w, N, K, transA ? 1 : stride_A, transA ? stride_A : 1,
                transB ? stride_B : 1, transB ? 1 : stride_B, stride_out, trans_output,
                broadcast_type_C, alpha, beta);
            return gemm_cuda_check(cudaGetLastError(), "launch fused small GEMM");
        }

        cublasHandle_t handle;
        const int ret = gemm_cuda_handle(handle);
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
            const unsigned int threads_per_block = 256;
            const unsigned int blocks_per_grid = ((unsigned int)total + threads_per_block - 1) / threads_per_block;
            gemm_epilogue_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                static_cast<const float*>(C.gpu_data), static_cast<float*>(output.gpu_data), total, output.w, N,
                stride_out, trans_output, broadcast_type_C, alpha, beta);
            return gemm_cuda_check(cudaGetLastError(), "launch GEMM epilogue");
        }
        return 0;
    }

    template<typename T>
    struct __align__(16) GemmVector8
    {
        T values[8];
    };

    // Dense A * B^T. Two threads load a contiguous 16-element segment per
    // row, then share its FP32 expansion across the entire 32x32 tile.
    template<typename T>
    static __global__ void gemm_dense_tile_kernel(const void* A_data, const void* B_data, void* output_data,
                                                  int N, int K, float alpha)
    {
        // The two halves of a row land 8 * 34 floats apart, in disjoint banks.
        __shared__ float left[16][34];
        __shared__ float right[16][34];
        const int tid = threadIdx.x;
        const int row = blockIdx.y * 32;
        const int col = blockIdx.x * 32;
        const int line = tid / 2;
        const int half_row = tid & 1;
        const GemmVector8<T>* A = static_cast<const GemmVector8<T>*>(A_data) + (size_t)(row + line) * (K / 8) + half_row;
        const GemmVector8<T>* B = static_cast<const GemmVector8<T>*>(B_data) + (size_t)(col + line) * (K / 8) + half_row;
        T* output = static_cast<T*>(output_data);
        GemmVector8<T> a = *A;
        GemmVector8<T> b = *B;
        const int x = tid % 8;
        const int y = tid / 8;
        float sum[4][4] = {};
        for (int base = 0; base < K; base += 16)
        {
            #pragma unroll
            for (int t = 0; t < 8; t++)
            {
                left[half_row * 8 + t][line] = a.values[t];
                right[half_row * 8 + t][line] = b.values[t];
            }
            __syncthreads();

            // Fetch the next pair while the current tile is in use.
            if (base + 16 < K)
            {
                a = A[base / 8 + 2];
                b = B[base / 8 + 2];
            }
            #pragma unroll
            for (int k = 0; k < 16; k++)
            {
                #pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    #pragma unroll
                    for (int j = 0; j < 4; j++)
                        sum[i][j] += left[k][y + 8 * i] * right[k][x + 8 * j];
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            #pragma unroll
            for (int j = 0; j < 4; j++)
                output[(size_t)(row + y + 8 * i) * N + col + x + 8 * j] = alpha * sum[i][j];
        }
    }

    template<typename T>
    static __global__ void gemm_expand_kernel(const T* A, const T* B, float* a, float* b, int count_A, int count_B)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count_A)
            a[i] = (float)A[i];
        if (i < count_B)
            b[i] = (float)B[i];
    }

    template<typename T>
    static __global__ void gemm_store_kernel(const float* src, T* dst, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count)
            dst[i] = src[i];
    }

    // In column-major order, each column of B^T * A^T uses the same
    // N-element bias. A zero leading dimension broadcasts it without a copy.
    static int gemm_column_bias(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                                int M, int N, int K, const Option& opt)
    {
        // A short, narrow product is cheaper in one launch without staging.
        const bool narrow = A.elemsize == 2u;
        if (narrow && N < 64 && K < 64)
            return 1;

        int device;
        if (gemm_cuda_check(cudaGetDevice(&device), "query device"))
            return -1;

        if (narrow)
        {
            int major;
            if (gemm_cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "query compute capability"))
                return -1;
            if (major < (opt.use_bf16_storage ? 8 : 7))
                return 1;
        }

        // Keep the bias in FP32 and round only after the addition. For 16-bit
        // output, reuse at most 64 MiB of FP32 rows on the same stream.
        CudaMat scratch;
        int tile = M;
        if (output.elemsize == 2u)
        {
            const int max_rows = (16 * 1024 * 1024) / N;
            if (max_rows == 0)
                return 1;
            tile = M < max_rows ? M : max_rows;
            CudaAllocator* allocator = opt.workspace_cudaallocator;
            if (!allocator && opt.use_local_pool_allocator)
                allocator = CudaAllocator::get_device_pool(device);
            scratch.create(N, tile, (size_t)4u, allocator);
            if (scratch.empty())
                return 1;
        }

        cublasLtHandle_t handle;
        if (gemm_blas.get_lt(device, handle))
            return -1;
        const cudaDataType_t type = narrow ? (opt.use_bf16_storage ? CUDA_R_16BF : CUDA_R_16F) : CUDA_R_32F;
        const cublasOperation_t trans = CUBLAS_OP_T;
        cublasLtMatmulDescOpaque_t op;
        cublasLtMatrixLayoutOpaque_t b;
        if (gemm_cuda_check_blas(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "initialize biased product")
            || gemm_cuda_check_blas(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)), "set B transpose")
            || gemm_cuda_check_blas(cublasLtMatrixLayoutInit(&b, type, K, N, K), "describe B"))
            return -1;

        const float one = 1.f;
        for (int start = 0; start < M; start += tile)
        {
            const int rows = M - start < tile ? M - start : tile;
            cublasLtMatrixLayoutOpaque_t a, c, d;
            if (gemm_cuda_check_blas(cublasLtMatrixLayoutInit(&a, type, K, rows, K), "describe A")
                || gemm_cuda_check_blas(cublasLtMatrixLayoutInit(&c, CUDA_R_32F, N, rows, 0), "describe column bias")
                || gemm_cuda_check_blas(cublasLtMatrixLayoutInit(&d, CUDA_R_32F, N, rows, N), "describe output"))
                return -1;

            const void* input = static_cast<const unsigned char*>(A.gpu_data) + (size_t)start * K * A.elemsize;
            float* product = output.elemsize == 4u ? static_cast<float*>(output.gpu_data) : static_cast<float*>(scratch.gpu_data);
            const cublasStatus_t status = cublasLtMatmul(handle, &op, &one, B.gpu_data, &b, input, &a, &one,
                                                        C.gpu_data, &c, product, &d, 0, 0, 0, cudaStreamLegacy);
            if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH)
                return 1;
            if (gemm_cuda_check_blas(status, "submit biased GEMM") || gemm_cuda_check(cudaGetLastError(), "launch biased GEMM"))
                return -1;

            if (output.elemsize == 2u)
            {
                const int count = rows * N;
                const int threads_per_block = 256;
                const int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
                if (opt.use_bf16_storage)
                    gemm_store_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                        product, static_cast<GemmStorage16<true>*>(output.gpu_data) + (size_t)start * N, count);
                else
                    gemm_store_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                        product, static_cast<GemmStorage16<false>*>(output.gpu_data) + (size_t)start * N, count);
                if (gemm_cuda_check(cudaGetLastError(), "store biased product"))
                    return -1;
            }
        }
        gemm_algorithm = narrow ? (opt.use_bf16_storage ? "lt_bf16_bias" : "lt_fp16_bias") : "lt_fp32_bias";
        return 0;
    }

    // Expand both dense 16-bit operands in one launch. An FP32 operand
    // aliases its input with a zero conversion count. cuBLAS stays FP32.
    template<typename T>
    static int gemm_dense_narrow(const CudaMat& A, const CudaMat& B, CudaMat& output, int M, int N, int K,
                                 bool transA, bool transB, bool trans_output, float alpha, const Option& opt)
    {
        CudaAllocator* allocator = opt.workspace_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            int device;
            if (gemm_cuda_check(cudaGetDevice(&device), "query workspace device"))
                return -1;
            allocator = CudaAllocator::get_device_pool(device);
        }
        CudaMat a, b, product;
        const int count_A = A.elemsize == 2u ? A.w * A.h : 0;
        const int count_B = B.elemsize == 2u ? B.w * B.h : 0;
        if (count_A)
            a.create(A.w, A.h, (size_t)4u, allocator);
        else
            a = A;
        if (count_B)
            b.create(B.w, B.h, (size_t)4u, allocator);
        else
            b = B;
        if (!a.gpu_data || !b.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  FP32 input workspace allocation failed");
            return -100;
        }
        product.create(output.w, output.h, (size_t)4u, allocator);
        if (!product.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  FP32 product workspace allocation failed");
            return -100;
        }

        const int threads_per_block = 256;
        const int max_count = count_A > count_B ? count_A : count_B;
        int blocks_per_grid = (max_count + threads_per_block - 1) / threads_per_block;
        gemm_expand_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
            static_cast<const T*>(A.gpu_data), static_cast<const T*>(B.gpu_data),
            static_cast<float*>(a.gpu_data), static_cast<float*>(b.gpu_data), count_A, count_B);
        int ret = gemm_cuda_check(cudaGetLastError(), "expand 16-bit operands");
        if (ret)
            return ret;

        ret = gemm_cuda_fp32(a, b, CudaMat(), product, M, N, K, transA, transB, trans_output, -1, alpha, 0.f);
        if (ret)
            return ret;
        const int count = M * N;
        blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
        gemm_store_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
            static_cast<const float*>(product.gpu_data), static_cast<T*>(output.gpu_data), count);
        return gemm_cuda_check(cudaGetLastError(), "store 16-bit product");
    }

    template<typename Kernel>
    static int gemm_mma_available(Kernel kernel, bool& supported)
    {
        int device;
        if (gemm_cuda_check(cudaGetDevice(&device), "query MMA device"))
            return -1;
        // The runtime may select an older PTX image on a newer device.
        static thread_local int last_device = -1;
        static thread_local bool available = false;
        if (last_device != device)
        {
            cudaFuncAttributes attr = {};
            if (gemm_cuda_check(cudaFuncGetAttributes(&attr, kernel), "query MMA kernel capability"))
                return -1;
            available = attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
            last_device = device;
        }
        supported = available;
        return 0;
    }

    // A warp produces one 16 x 8 output fragment. Adjacent K halves
    // remain in their native order for FP32 accumulation.
    template<bool bf16>
    static __global__ void gemm_dense_mma_kernel(const int* A, const int* B, GemmStorage16<bf16>* output, int N, int K)
    {
#if __CUDA_ARCH__ >= 800
        const int lane = threadIdx.x & 31;
        const int i = blockIdx.y * 16 + lane / 4;
        const int j = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8;
        const int t = lane & 3;
        const int* a = A + i * (K / 2) + t;
        const int* b = B + (j + lane / 4) * (K / 2) + t;
        float d[4] = {};
        #pragma unroll 4
        for (int k = 0; k < K / 2; k += 8)
        {
            const int a0 = a[k];
            const int a1 = a[k + 4 * K];
            const int a2 = a[k + 4];
            const int a3 = a[k + 4 * K + 4];
            const int b0 = b[k];
            const int b1 = b[k + 4];
            if (bf16)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            else
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        #pragma unroll
        for (int r = 0; r < 4; r++)
        {
            GemmStorage16<bf16>& dst = output[(i + r / 2 * 8) * N + j + t * 2 + (r & 1)];
            if (bf16)
            {
                // Match the native cuBLAS output conversion (round to nearest even).
                asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(dst.bits) : "f"(d[r]));
            }
            else
                dst = d[r];
        }
#endif
    }

    static __device__ __forceinline__ float gemm_warp_max(float value)
    {
        for (int offset = 16; offset; offset >>= 1)
            value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
        return value;
    }

#if NCNN_INT8
    // One contiguous group of up to 4 activations per thread per pass.
    // Reuse the loaded values for the max reduction and quantization.
    template<typename T, int Passes>
    static __global__ void gemm_pack_row_kernel(const ushort4* A, char4* packed, float* descales,
                                               int width, float B_scale)
    {
        const int tid = threadIdx.x;
        const int base = blockIdx.x * width + tid;
        ushort4 v[Passes] = {};
        float maximum = 0.f;
        #pragma unroll
        for (int p = 0; p < Passes; p++)
        {
            if (tid + p * 256 < width)
                v[p] = A[base + p * 256];
            const float a = fmaxf(fabsf((float)T{v[p].x}), fabsf((float)T{v[p].y}));
            const float b = fmaxf(fabsf((float)T{v[p].z}), fabsf((float)T{v[p].w}));
            maximum = fmaxf(maximum, fmaxf(a, b));
        }
        __shared__ float maxima[8];
        maximum = gemm_warp_max(maximum);
        if (!(tid & 31))
            maxima[tid / 32] = maximum;
        __syncthreads();
        maximum = gemm_warp_max((tid & 31) < 8 ? maxima[tid & 31] : 0.f);
        const float scale = maximum == 0.f ? 1.f : 127.f / maximum;
        if (tid == 0)
            descales[blockIdx.x] = 1.f / (scale * B_scale);
        #pragma unroll
        for (int p = 0; p < Passes; p++)
        {
            if (tid + p * 256 < width)
            {
                char4 q;
                q.x = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].x} * scale)));
                q.y = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].y} * scale)));
                q.z = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].z} * scale)));
                q.w = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].w} * scale)));
                packed[base + p * 256] = q;
            }
        }
    }

    // One CTA per logical A row. Quantize only after finding the maximum
    // over the complete K dimension, including any transposed input.
    template<typename T>
    static __device__ __forceinline__ float gemm_quantize_int8_row(GemmOperand<T> A, signed char* packed,
                                                                  int K, int row_step, int k_step, float B_scale)
    {
        const int row = blockIdx.x;
        const int tid = threadIdx.x;
        const size_t start = (size_t)row * row_step;
        float maximum = 0.f;
        for (int k = tid; k < K; k += blockDim.x)
            maximum = fmaxf(maximum, fabsf(A[start + (size_t)k * k_step]));

        __shared__ float maxima[8];
        maximum = gemm_warp_max(maximum);
        if (!(tid & 31))
            maxima[tid / 32] = maximum;
        __syncthreads();
        maximum = gemm_warp_max((tid & 31) < 8 ? maxima[tid & 31] : 0.f);

        const float scale = maximum == 0.f ? 1.f : 127.f / maximum;
        for (int k = tid; k < K; k += blockDim.x)
        {
            const float q = roundf(A[start + (size_t)k * k_step] * scale);
            packed[k] = (signed char)fminf(127.f, fmaxf(-127.f, q));
        }
        return 1.f / (scale * B_scale);
    }

    template<typename T>
    static __global__ void gemm_quantize_int8_kernel(GemmOperand<T> A, signed char* packed, float* descales,
                                                     int K, int row_step, int k_step, float B_scale)
    {
        const float descale = gemm_quantize_int8_row(A, packed + (size_t)blockIdx.x * K, K, row_step, k_step, B_scale);
        if (threadIdx.x == 0)
            descales[blockIdx.x] = descale;
    }
#endif // NCNN_INT8

    template<typename T>
    struct GemmInt8Output
    {
        GemmOperand<T> C;
        void* data;
        int stride;
        int broadcast;
        bool transpose;
        bool narrow;
        float alpha;
        float beta;

        __device__ __forceinline__ void store_value(float value, int i, int j, int N) const
        {
            if (broadcast >= 0)
                value += beta * gemm_cuda_bias(C, broadcast, i, j, N);
            value *= alpha;
            const size_t index = transpose ? (size_t)j * stride + i : (size_t)i * stride + j;
            if (narrow)
                static_cast<T*>(data)[index] = value;
            else
                static_cast<float*>(data)[index] = value;
        }

        __device__ __forceinline__ void store(int sum, int i, int j, int N, float descale) const
        {
            store_value(__fmul_rn((float)sum, descale), i, j, N);
        }
    };

#if NCNN_INT8
    static __device__ __forceinline__ int gemm_warp_dot_int8(const signed char* a, const signed char* B,
                                                            int j, int N, int K, bool transB, bool packed_dot)
    {
        const int lane = threadIdx.x & 31;
        const signed char* b = B + (transB ? (size_t)j * K : j);
        int sum = 0;
#if __CUDA_ARCH__ >= 610
        if (packed_dot)
        {
            for (int k = lane; k < K / 4; k += 32)
                sum = __dp4a(reinterpret_cast<const int*>(a)[k], reinterpret_cast<const int*>(b)[k], sum);
        }
        else
#endif
        {
            for (int k = lane; k < K; k += 32)
                sum += (int)a[k] * b[transB ? k : (size_t)k * N];
        }
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        return sum;
    }

    // Short rows fit in shared memory. Reuse each quantized row across
    // columns without allocating a workspace or launching a second kernel.
    template<typename T>
    static __global__ void gemm_small_int8_kernel(GemmOperand<T> A, const signed char* B, GemmInt8Output<T> out,
                                                  int N, int K, int row_step, int k_step, float B_scale,
                                                  bool transB, bool packed_dot)
    {
        __shared__ __align__(4) signed char row[256];
        const float descale = gemm_quantize_int8_row(A, row, K, row_step, k_step, B_scale);
        __syncthreads();
        const int warps = blockDim.x / 32;
        for (int j = blockIdx.y * warps + threadIdx.x / 32; j < N; j += gridDim.y * warps)
        {
            const int sum = gemm_warp_dot_int8(row, B, j, N, K, transB, packed_dot);
            if (!(threadIdx.x & 31))
                out.store(sum, blockIdx.x, j, N, descale);
        }
    }

    template<typename T>
    static __global__ void gemm_dot_int8_kernel(const signed char* A, const signed char* B, const float* descales,
                                               GemmInt8Output<T> out, int count, int N, int K, bool transB, bool packed_dot)
    {
        const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (index >= count)
            return;
        const int i = index / N;
        const int j = index % N;
        const int sum = gemm_warp_dot_int8(A + (size_t)i * K, B, j, N, K, transB, packed_dot);
        if (!(threadIdx.x & 31))
            out.store(sum, i, j, N, descales[i]);
    }

    // One warp per column. Reuse each 16-byte weight vector across the rows.
    template<int Rows, typename T>
    static __global__ void gemm_vector_int8_kernel(const signed char* A, const signed char* B, const float* descales,
                                                  GemmInt8Output<T> out, int N, int K)
    {
        const int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (j >= N)
            return;
        const int lane = threadIdx.x & 31;
#if __CUDA_ARCH__ >= 610
        const int vectors = K / 16;
        const int4* a = reinterpret_cast<const int4*>(A);
        const int4* b = reinterpret_cast<const int4*>(B) + (size_t)j * vectors;
        int sums[Rows] = {};
        for (int k = lane; k < vectors; k += 32)
        {
            const int4 w = b[k];
            #pragma unroll
            for (int r = 0; r < Rows; r++)
            {
                const int4 v = a[r * vectors + k];
                sums[r] = __dp4a(v.x, w.x, sums[r]);
                sums[r] = __dp4a(v.y, w.y, sums[r]);
                sums[r] = __dp4a(v.z, w.z, sums[r]);
                sums[r] = __dp4a(v.w, w.w, sums[r]);
            }
        }

        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
        {
            #pragma unroll
            for (int r = 0; r < Rows; r++)
                sums[r] += __shfl_down_sync(0xffffffffu, sums[r], offset);
        }
#else
        int sums[Rows];
        for (int r = 0; r < Rows; r++)
            sums[r] = gemm_warp_dot_int8(A + (size_t)r * K, B, j, N, K, true, false);
#endif
        if (lane == 0)
        {
            #pragma unroll
            for (int r = 0; r < Rows; r++)
                out.store(sums[r], r, j, N, descales[r]);
        }
    }

    // Each warp consumes 16 weight rows. A second tile size reuses each
    // weight vector over 32 activations for long, wider products.
    // Adjacent lanes apply the same K permutation on both operands.
    template<int Rows, typename T>
    static __global__ void gemm_int8_mma_kernel(const int4* A, const int4* B, const float* descales,
                                               GemmInt8Output<T> out, int N, int K)
    {
#if __CUDA_ARCH__ >= 800
        const int lane = threadIdx.x & 31;
        const int i = blockIdx.y * Rows;
        const int j = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 16;
        if (j >= N)
            return;
        const int stride = K / 16;
        const int t = lane & 3;
        const int4* a = A + (size_t)(i + lane / 4) * stride + t;
        const int4* b = B + (size_t)(j + lane / 4) * stride + t;
        int sums[Rows / 8][4] = {};
        #pragma unroll 2
        for (int k = 0; k < stride; k += 4)
        {
            const int4 y = b[k];
            const int4 z = b[k + 8 * stride];
            #pragma unroll
            for (int s = 0; s < Rows / 8; s++)
            {
                const int4 x = a[k + s * 8 * stride];
                int* d = sums[s];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                             : "r"(y.x), "r"(z.x), "r"(y.y), "r"(z.y), "r"(x.x), "r"(x.y));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                             : "r"(y.z), "r"(z.z), "r"(y.w), "r"(z.w), "r"(x.z), "r"(x.w));
            }
        }
        #pragma unroll
        for (int s = 0; s < Rows / 8; s++)
        {
            #pragma unroll
            for (int r = 0; r < 2; r++)
            {
                const int row = i + s * 8 + t * 2 + r;
                const float descale = descales[row];
                out.store(sums[s][r], row, j + lane / 4, N, descale);
                out.store(sums[s][r + 2], row, j + lane / 4 + 8, N, descale);
            }
        }
#endif
    }

    template<typename T>
    static __global__ void gemm_dequantize_int8_kernel(const int* sums, const float* descales, GemmInt8Output<T> out, int count, int N)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < count)
            out.store(sums[index], index / N, index % N, N, descales[index / N]);
    }

    template<typename T>
    static int gemm_launch_int8(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                                int M, int N, int K, bool transA, bool transB, bool trans_output,
                                int broadcast, float alpha, float beta, float B_scale, const Option& opt)
    {
        const GemmOperand<T> a = {A.gpu_data, A.elemsize == 2u};
        const GemmOperand<T> c = {C.gpu_data, C.elemsize == 2u};
        const int a_stride = A.dims == 3 ? (int)A.cstep : A.w;
        const int out_stride = output.dims == 3 ? (int)output.cstep : output.w;
        const GemmInt8Output<T> out = {c, output.gpu_data, out_stride, broadcast, trans_output,
                                       output.elemsize == 2u, alpha, beta};
        const signed char* bq = static_cast<const signed char*>(B.gpu_data);
        const int threads_per_block = 256;
        const int count = M * N;
        const bool packed_dot = opt.use_int8_storage && opt.use_int8_arithmetic && transB && K % 4 == 0;
        if (K <= 256 && N <= 128 && (size_t)count * K < 512 * 1024)
        {
            // Split columns only when there are too few independent rows
            // and repeating the short quantization is inexpensive.
            const int groups = M <= 16 && K <= 128 ? (N + 15) / 16 : 1;
            const dim3 blocks_per_grid(M, groups);
            gemm_small_int8_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                a, bq, out, N, K, transA ? 1 : a_stride, transA ? a_stride : 1, B_scale, transB, packed_dot);
            return gemm_cuda_check(cudaGetLastError(), "launch fused INT8 product");
        }

        CudaAllocator* allocator = opt.workspace_cudaallocator;
        if (!allocator && opt.use_local_pool_allocator)
        {
            int device;
            if (gemm_cuda_check(cudaGetDevice(&device), "query workspace device"))
                return -1;
            allocator = CudaAllocator::get_device_pool(device);
        }

        // A single warp handles short sequences and arbitrary tails. For
        // larger aligned products reuse B across rows in cuBLAS, limiting
        // the extra INT32 output workspace to 64 MiB.
        // Avoid rereading the same weight tile for each group of eight
        // queries once there are enough output tiles to fill the device.
        const bool wide_mma = count > 128 * 1024 && count <= 512 * 1024 && M % 32 == 0 && K <= 8192;
        bool mma = false;
        if (packed_dot && M % 8 == 0 && M <= 8 * 65535 && N % 16 == 0 && K % 64 == 0 && K <= INT_MAX / 16384
            && count >= 8192 && (count <= 128 * 1024 || wide_mma) && (uintptr_t)bq % 16 == 0
            && gemm_mma_available(gemm_int8_mma_kernel<8, T>, mma))
            return -1;
        const bool vector_dot = packed_dot && (M == 1 || M == 8) && N >= 256 && K >= 256
                                && K % 16 == 0 && (uintptr_t)bq % 16 == 0;
        const bool use_blas = !mma && !vector_dot && packed_dot && M >= 4 && N % 4 == 0
                              && (size_t)count * K >= 512 * 1024 && count <= 16 * 1024 * 1024;
        const size_t packed_words = ((size_t)M * K + 3) / 4;
        const size_t words = packed_words + M + (use_blas ? count : 0);
        CudaMat workspace;
        if (words <= INT_MAX)
            workspace.create((int)words, (size_t)4u, allocator);
        if (workspace.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  INT8 activation workspace allocation failed");
            return -100;
        }
        signed char* aq = static_cast<signed char*>(workspace.gpu_data);
        float* scales = static_cast<float*>(workspace.gpu_data) + packed_words;
        if (!transA && a.narrow && a_stride == K && K % 4 == 0 && K <= 6144 && (uintptr_t)a.data % 8 == 0)
        {
            if (K <= 1024)
                gemm_pack_row_kernel<T, 1><<<M, threads_per_block, 0, cudaStreamLegacy>>>(
                    static_cast<const ushort4*>(a.data), reinterpret_cast<char4*>(aq), scales, K / 4, B_scale);
            else
                gemm_pack_row_kernel<T, 6><<<M, threads_per_block, 0, cudaStreamLegacy>>>(
                    static_cast<const ushort4*>(a.data), reinterpret_cast<char4*>(aq), scales, K / 4, B_scale);
        }
        else
            gemm_quantize_int8_kernel<<<M, threads_per_block, 0, cudaStreamLegacy>>>(
                a, aq, scales, K, transA ? 1 : a_stride, transA ? a_stride : 1, B_scale);
        if (gemm_cuda_check(cudaGetLastError(), "quantize INT8 activations"))
            return -1;

        if (mma && (uintptr_t)aq % 16 == 0)
        {
            const dim3 blocks_per_grid((N - 1) / (wide_mma ? 16 : 32) + 1, M / (wide_mma ? 32 : 8));
            const int4* pa = reinterpret_cast<const int4*>(aq);
            const int4* pb = reinterpret_cast<const int4*>(bq);
            if (wide_mma)
                gemm_int8_mma_kernel<32><<<blocks_per_grid, 32, 0, cudaStreamLegacy>>>(pa, pb, scales, out, N, K);
            else
                gemm_int8_mma_kernel<8><<<blocks_per_grid, 64, 0, cudaStreamLegacy>>>(pa, pb, scales, out, N, K);
            return gemm_cuda_check(cudaGetLastError(), "launch INT8 tensor product");
        }

        if (vector_dot && (uintptr_t)aq % 16 == 0)
        {
            const int blocks_per_grid = (N - 1) / (threads_per_block / 32) + 1;
            auto kernel = M == 1 ? gemm_vector_int8_kernel<1, T> : gemm_vector_int8_kernel<8, T>;
            kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(aq, bq, scales, out, N, K);
            return gemm_cuda_check(cudaGetLastError(), "launch vectorized INT8 dot product");
        }

        if (use_blas)
        {
            cublasHandle_t handle;
            if (gemm_cuda_handle(handle) != 0)
                return -1;

            // cuBLAS sees the NCNN rows of B and quantized A as columns.
            // Keep the product integer until the fused scale/bias epilogue.
            int* sums = reinterpret_cast<int*>(scales + M);
            const int one = 1;
            const int zero = 0;
            const cublasStatus_t status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
                                                       &one, bq, CUDA_R_8I, K, aq, CUDA_R_8I, K,
                                                       &zero, sums, CUDA_R_32I, N, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
            if (gemm_cuda_check_blas(status, "submit INT8 GEMM") || gemm_cuda_check(cudaGetLastError(), "launch INT8 GEMM"))
                return -1;

            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            gemm_dequantize_int8_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(sums, scales, out, count, N);
            return gemm_cuda_check(cudaGetLastError(), "dequantize INT32 product");
        }

        const int blocks_per_grid = (count - 1) / (threads_per_block / 32) + 1;
        gemm_dot_int8_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(aq, bq, scales, out, count, N, K, transB, packed_dot);
        return gemm_cuda_check(cudaGetLastError(), "launch INT8 dot product");
    }

    int gemm_cuda_int8(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                       int M, int N, int K, bool transA, bool transB, bool trans_output,
                       int broadcast_type_C, float alpha, float beta, float B_scale, const Option& opt)
    {
        gemm_algorithm = "w8a8";
        if (opt.use_bf16_storage)
            return gemm_launch_int8<GemmStorage16<true>>(A, B, C, output, M, N, K, transA, transB, trans_output,
                                                         broadcast_type_C, alpha, beta, B_scale, opt);
        return gemm_launch_int8<GemmStorage16<false>>(A, B, C, output, M, N, K, transA, transB, trans_output,
                                                      broadcast_type_C, alpha, beta, B_scale, opt);
    }
#endif // NCNN_INT8

#if NCNN_WEIGHT_QUANT
    template<typename T>
    struct GemmWeightInput
    {
        GemmOperand<T> A;
        const float* scales;
        int row_step;
        int k_step;

        __device__ __forceinline__ float load(int i, int k) const
        {
            const float value = A[(size_t)i * row_step + (size_t)k * k_step];
            return scales ? value * scales[k] : value;
        }
    };

    // Each stage touches disjoint sets of four values. The next kernel in
    // the same stream sees the entire preceding stage, even for large groups.
    template<typename T>
    static __global__ void gemm_rotate_kernel(GemmWeightInput<T> src, float* dst, int count, int K, int stride)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= count)
            return;

        const int i = index / (K / 4);
        const int t = index % (K / 4);
        const int k = t / stride * (4 * stride) + t % stride;
        const float a = src.load(i, k);
        const float b = src.load(i, k + stride);
        const float c = src.load(i, k + 2 * stride);
        const float d = src.load(i, k + 3 * stride);
        const float sum = (a + b + c + d) * 0.5f;
        float* p = dst + (size_t)i * K + k;
        p[0] = sum - d;
        p[stride] = sum - c;
        p[2 * stride] = sum - b;
        p[3 * stride] = sum - a;
    }

    // One CTA quantizes a whole DiT row or one K block. Do not include
    // padding in absmax, and keep the original FP32 descale for zero rows.
    template<typename T>
    static __global__ void gemm_quantize_blocks_kernel(GemmWeightInput<T> src, signed char* dst, float* descales,
                                                       int K, int groups, int block_size)
    {
        const int i = blockIdx.x / groups;
        const int start = (blockIdx.x % groups) * block_size;
        const int length = min(block_size, K - start);
        const int tid = threadIdx.x;
        float maximum = 0.f;
        for (int t = tid; t < length; t += blockDim.x)
            maximum = fmaxf(maximum, fabsf(src.load(i, start + t)));
        maximum = gemm_warp_max(maximum);
        if (blockDim.x > 32)
        {
            __shared__ float maxima[8];
            if ((tid & 31) == 0)
                maxima[tid / 32] = maximum;
            __syncthreads();
            maximum = gemm_warp_max((tid & 31) < 8 ? maxima[tid & 31] : 0.f);
        }

        const float scale = maximum == 0.f ? 1.f : __fdiv_rn(127.f, maximum);
        for (int t = tid; t < length; t += blockDim.x)
        {
            const float q = roundf(src.load(i, start + t) * scale);
            dst[(size_t)i * K + start + t] = (signed char)fminf(127.f, fmaxf(-127.f, q));
        }
        if (tid == 0)
            descales[blockIdx.x] = __fdiv_rn(maximum, 127.f);
    }

    struct GemmPackedWeights
    {
        const unsigned char* data;
        const void* scales;
        int row_bytes;
        int groups;
        int block_size;
        int term;

        __device__ __forceinline__ float scale(int j, int g) const
        {
            const size_t index = (size_t)j * groups + g;
            if (term == 900)
                return __half2float(__ushort_as_half(static_cast<const unsigned short*>(scales)[index]));
            return static_cast<const float*>(scales)[index];
        }
    };

    // Raw little-endian signed codes. The final 6-bit value may occupy
    // only one byte; read its neighbour only when the code crosses a byte.
    template<int Bits>
    static __device__ __forceinline__ int gemm_unpack_weight(const unsigned char* row, int k)
    {
        if (Bits == 8)
            return (signed char)row[k];
        const size_t bit = (size_t)k * Bits;
        const int shift = bit & 7;
        const unsigned char* p = row + (bit >> 3);
        int v = p[0];
        if (shift + Bits > 8)
            v |= (int)p[1] << 8;
        const int sign = 1 << (Bits - 1);
        return (((v >> shift) & (2 * sign - 1)) ^ sign) - sign;
    }

    // DiT has one multiplier per output channel. Read four adjacent
    // activations and weights at a time, with FP32 products and sums.
    template<int Rows, typename T>
    static __global__ void gemm_channel_float_kernel(const ushort4* A, int stride, const char4* B, const float* scales,
                                                     GemmInt8Output<T> out, int count, int N, int vectors)
    {
        const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (index >= count)
            return;
        const int i = index / N * Rows;
        const int j = index % N;
        const int lane = threadIdx.x & 31;
        float sums[Rows] = {};
        for (int k = lane; k < vectors; k += 32)
        {
            const char4 b = B[(size_t)j * vectors + k];
            #pragma unroll
            for (int r = 0; r < Rows; r++)
            {
                const ushort4 a = A[(size_t)(i + r) * stride + k];
                sums[r] += (float)T{a.x} * b.x;
                sums[r] += (float)T{a.y} * b.y;
                sums[r] += (float)T{a.z} * b.z;
                sums[r] += (float)T{a.w} * b.w;
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; r++)
        {
            for (int offset = 16; offset; offset >>= 1)
                sums[r] += __shfl_down_sync(0xffffffffu, sums[r], offset);
            if (lane == 0)
                out.store_value(sums[r] * scales[j], i + r, j, N);
        }
    }

    // Reuse a decoded B row across a short tile of independent A rows.
    // A one-row tile also covers odd M and small products without padding.
    template<int Bits, int Rows, typename T>
    static __global__ void gemm_weight_float_kernel(GemmWeightInput<T> A, GemmPackedWeights B, GemmInt8Output<T> out,
                                                    int count, int N, int K)
    {
        const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (index >= count)
            return;
        const int i = index / N * Rows;
        const int j = index % N;
        const int lane = threadIdx.x & 31;
        const unsigned char* row = B.data + (size_t)j * B.row_bytes;
        float sums[Rows] = {};
        for (int g = 0; g < B.groups; g++)
        {
            const int start = g * B.block_size;
            const int length = min(B.block_size, K - start);
            const float scale = B.scale(j, g);
            const float factor = Bits == 8 ? scale : __fdiv_rn(1.f, scale);
            float dots[Rows] = {};
            for (unsigned int t = lane; t < (unsigned int)length; t += 32)
            {
                const int k = start + t;
                const int q = gemm_unpack_weight<Bits>(row, k);
                const float b = Bits == 8 ? (float)q : q * factor;
                #pragma unroll
                for (int r = 0; r < Rows; r++)
                    dots[r] += A.load(i + r, k) * b;
            }
            #pragma unroll
            for (int r = 0; r < Rows; r++)
                sums[r] += Bits == 8 ? dots[r] * factor : dots[r];
        }
        #pragma unroll
        for (int r = 0; r < Rows; r++)
        {
            for (int offset = 16; offset; offset >>= 1)
                sums[r] += __shfl_down_sync(0xffffffffu, sums[r], offset);
            if (lane == 0)
                out.store_value(sums[r], i + r, j, N);
        }
    }

    static __device__ __forceinline__ int gemm_unpack_four_int4(unsigned int packed)
    {
        // Scatter four nibbles into byte lanes and extend each sign bit.
        const unsigned int bytes = (packed & 0x000fu) | ((packed & 0x00f0u) << 4)
                                   | ((packed & 0x0f00u) << 8) | ((packed & 0xf000u) << 12);
        return (int)(bytes | ((bytes & 0x08080808u) * 0x1eu));
    }

    template<int Bits, int Rows, typename T>
    static __global__ void gemm_weight_int8_kernel(const signed char* A, const float* descales, GemmPackedWeights B,
                                                   GemmInt8Output<T> out, int count, int N, int K, int first_row)
    {
        const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (index >= count)
            return;
        const int i = first_row + index / N * Rows;
        const int j = index % N;
        const int lane = threadIdx.x & 31;
        const signed char* a = A + (size_t)i * K;
        const unsigned char* b = B.data + (size_t)j * B.row_bytes;
        float sums[Rows] = {};
        for (int g = 0; g < B.groups; g++)
        {
            const int start = g * B.block_size;
            const int length = min(B.block_size, K - start);
            int dots[Rows] = {};
#if __CUDA_ARCH__ >= 610
            if (K % 4 == 0 && (uintptr_t)a % 4 == 0 && (uintptr_t)b % (Bits == 4 ? 2 : 4) == 0)
            {
                for (int t = lane * 4; t < length; t += 128)
                {
                    const int k = start + t;
                    const int bv = Bits == 8 ? reinterpret_cast<const int*>(b)[k / 4]
                                             : gemm_unpack_four_int4(reinterpret_cast<const unsigned short*>(b)[k / 4]);
                    #pragma unroll
                    for (int r = 0; r < Rows; r++)
                    {
                        const int av = reinterpret_cast<const int*>(a + (size_t)r * K)[k / 4];
                        dots[r] = __dp4a(av, bv, dots[r]);
                    }
                }
            }
            else
#endif
            {
                for (int t = lane; t < length; t += 32)
                {
                    const int q = gemm_unpack_weight<Bits>(b, start + t);
                    #pragma unroll
                    for (int r = 0; r < Rows; r++)
                        dots[r] += (int)a[(size_t)r * K + start + t] * q;
                }
            }
            #pragma unroll
            for (int r = 0; r < Rows; r++)
            {
#if __CUDA_ARCH__ >= 800
                dots[r] = __reduce_add_sync(0xffffffffu, dots[r]);
#else
                for (int offset = 16; offset; offset >>= 1)
                    dots[r] += __shfl_down_sync(0xffffffffu, dots[r], offset);
#endif
            }
            if (lane == 0)
            {
                const float scale = B.scale(j, g);
                #pragma unroll
                for (int r = 0; r < Rows; r++)
                {
                    const float product = dots[r] * descales[(size_t)(i + r) * B.groups + g];
                    sums[r] += B.term < 900 ? __fdiv_rn(product, scale) : product * scale;
                }
            }
        }
        if (lane == 0)
        {
            #pragma unroll
            for (int r = 0; r < Rows; r++)
                out.store_value(sums[r], i + r, j, N);
        }
    }

    // Each warp computes 32 x 16 outputs. The four lanes in a group load
    // adjacent K fragments from one row of A or one packed row of transposed B.
    template<typename T>
    static __global__ void gemm_weight_mma_kernel(const int* A, const float* descales, GemmPackedWeights B,
                                                  GemmInt8Output<T> out, int M, int N, int K)
    {
#if __CUDA_ARCH__ >= 800
        const int lane = threadIdx.x & 31;
        // Keep adjacent CTAs on the same columns so that packed B and its
        // scales can be reused even when the whole matrix does not fit L2.
        const int row = blockIdx.x * 32 + lane / 4;
        const int col = (blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32) * 16;
        if (col >= N)
            return;

        // All lanes participate even in the last tile. Replicate a valid A
        // row there and predicate only the final stores.
        const int t = lane % 4;
        int rows[4];
        #pragma unroll
        for (int i = 0; i < 4; i++)
            rows[i] = min(row + i * 8, M - 1);
        float sums[4][4] = {};
        for (int g = 0; g < B.groups; g++)
        {
            // Accumulators cannot span blocks with different A or B scales.
            int dots[2][2][4] = {};
            for (int k = g * B.block_size; k < (g + 1) * B.block_size; k += 32)
            {
                int av[4][2];
                #pragma unroll
                for (int i = 0; i < 4; i++)
                {
                    const int* a = A + (size_t)rows[i] * (K / 4) + k / 4 + t;
                    av[i][0] = a[0];
                    av[i][1] = a[4];
                }
                #pragma unroll
                for (int j = 0; j < 2; j++)
                {
                    const unsigned char* b = B.data + (size_t)(col + j * 8 + lane / 4) * B.row_bytes + k / 2;
                    const unsigned short* p = reinterpret_cast<const unsigned short*>(b) + t;
                    const int b0 = gemm_unpack_four_int4(p[0]);
                    const int b1 = gemm_unpack_four_int4(p[4]);
                    #pragma unroll
                    for (int i = 0; i < 2; i++)
                    {
                        int* d = dots[i][j];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                                     : "r"(av[i * 2][0]), "r"(av[i * 2 + 1][0]), "r"(av[i * 2][1]), "r"(av[i * 2 + 1][1]),
                                       "r"(b0), "r"(b1));
                    }
                }
            }

            float scales[4];
            #pragma unroll
            for (int j = 0; j < 4; j++)
                scales[j] = static_cast<const float*>(B.scales)[(size_t)(col + j / 2 * 8 + t * 2 + j % 2) * B.groups + g];
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const float descale = descales[(size_t)rows[i] * B.groups + g];
                #pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    const int dot = dots[i / 2][j / 2][i % 2 * 2 + j % 2];
                    sums[i][j] += __fdiv_rn(dot * descale, scales[j]);
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            if (row + i * 8 < M)
            {
                #pragma unroll
                for (int j = 0; j < 4; j++)
                    out.store_value(sums[i][j], row + i * 8, col + j / 2 * 8 + t * 2 + j % 2, N);
            }
        }
#endif
    }

    template<typename T>
    static int gemm_weight_mma_available(bool& supported)
    {
        int device;
        if (gemm_cuda_check(cudaGetDevice(&device), "query W4A8 device"))
            return -1;

        // An older PTX image can be JIT-compiled on a newer GPU. Check the
        // virtual architecture of the selected kernel as well as the device.
        static thread_local int last_device = -1;
        static thread_local bool available = false;
        if (device != last_device)
        {
            int major;
            if (gemm_cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "query W4A8 device capability"))
                return -1;
            cudaFuncAttributes attr = {};
            if (major >= 8 && gemm_cuda_check(cudaFuncGetAttributes(&attr, gemm_weight_mma_kernel<T>), "query W4A8 kernel capability"))
                return -1;
            available = major >= 8 && attr.ptxVersion >= 80;
            last_device = device;
        }
        supported = available;
        return 0;
    }

    template<int Rows, typename T>
    static int gemm_launch_weight_dot(GemmWeightInput<T> src, GemmPackedWeights weights, GemmInt8Output<T> out,
                                      const signed char* aq, const float* factors, int M, int N, int K, int bits, int first_row = 0)
    {
        const int count = M / Rows * N;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / (threads_per_block / 32) + 1;
        if (aq)
        {
            if (bits == 4)
                gemm_weight_int8_kernel<4, Rows><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(aq, factors, weights, out, count, N, K, first_row);
            else
                gemm_weight_int8_kernel<8, Rows><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(aq, factors, weights, out, count, N, K, 0);
        }
        else if (weights.term >= 901 && src.A.narrow && src.k_step == 1 && K % 4 == 0 && src.row_step % 4 == 0
                 && (uintptr_t)src.A.data % 8 == 0)
        {
            gemm_channel_float_kernel<Rows><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                static_cast<const ushort4*>(src.A.data), src.row_step / 4, reinterpret_cast<const char4*>(weights.data),
                static_cast<const float*>(weights.scales), out, count, N, K / 4);
        }
        else if (bits == 4)
            gemm_weight_float_kernel<4, Rows><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(src, weights, out, count, N, K);
        else if (bits == 6)
            gemm_weight_float_kernel<6, Rows><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(src, weights, out, count, N, K);
        else
            gemm_weight_float_kernel<8, Rows><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(src, weights, out, count, N, K);
        return gemm_cuda_check(cudaGetLastError(), aq ? "launch packed integer product" : "launch packed floating-point product");
    }

    template<typename T>
    static int gemm_launch_weight_quantized(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                                             const CudaMat& scales, const CudaMat& input_scales, const GemmWeightQuantization& quant,
                                             int M, int N, int K, bool transA, bool trans_output, int broadcast,
                                             float alpha, float beta, int term, const Option& opt)
    {
        const int a_stride = A.dims == 3 ? (int)A.cstep : A.w;
        const int out_stride = output.dims == 3 ? (int)output.cstep : output.w;
        GemmWeightInput<T> src = {{A.gpu_data, A.elemsize == 2u}, static_cast<const float*>(input_scales.gpu_data),
                                  transA ? 1 : a_stride, transA ? a_stride : 1};
        const GemmInt8Output<T> out = {{C.gpu_data, C.elemsize == 2u}, output.gpu_data, out_stride,
                                       broadcast, trans_output, output.elemsize == 2u, alpha, beta};
        const int groups = (K - 1) / quant.block_size + 1;
        const GemmPackedWeights weights = {static_cast<const unsigned char*>(B.gpu_data), scales.gpu_data, B.w,
                                           groups, quant.block_size, term};
        const bool quantize_A = (quant.bits == 8 && term < 900)
                                || (opt.use_int8_inference && (term == 900 || term == 902 || quant.w4a8));
        CudaAllocator* allocator = opt.workspace_cudaallocator;
        if ((quant.rotation || quantize_A) && !allocator && opt.use_local_pool_allocator)
        {
            int device;
            if (gemm_cuda_check(cudaGetDevice(&device), "query weight quantization workspace device"))
                return -1;
            allocator = CudaAllocator::get_device_pool(device);
        }

        CudaMat rotated;
        const int threads_per_block = 256;
        if (quant.rotation)
        {
            rotated.create(K, M, (size_t)4u, allocator);
            if (rotated.empty())
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  rotation workspace allocation failed");
                return -100;
            }
            const int count = M * K / 4;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            for (int stride = 1; stride < quant.rotation; stride *= 4)
            {
                gemm_rotate_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                    src, static_cast<float*>(rotated.gpu_data), count, K, stride);
                if (gemm_cuda_check(cudaGetLastError(), "launch activation rotation"))
                    return -1;
                src = {{rotated.gpu_data, false}, 0, K, 1};
            }
        }

        CudaMat packed;
        CudaMat descales;
        signed char* aq = 0;
        float* factors = 0;
        if (quantize_A)
        {
            packed.create(K, M, (size_t)1u, allocator);
            descales.create(groups, M, (size_t)4u, allocator);
            if (packed.empty() || descales.empty())
            {
                NCNN_LOGE("  *  CUDA Gemm forward failed  quantized activation workspace allocation failed");
                return -100;
            }
            aq = static_cast<signed char*>(packed.gpu_data);
            factors = static_cast<float*>(descales.gpu_data);
            gemm_quantize_blocks_kernel<<<M * groups, quant.block_size <= 128 ? 32 : 256, 0, cudaStreamLegacy>>>(
                src, aq, factors, K, groups, quant.block_size);
            if (gemm_cuda_check(cudaGetLastError(), "launch block activation quantization"))
                return -1;
        }

        // MMA reads complete K groups and 16 output columns per warp.
        // Unaligned weights, short products and partial groups use the
        // generic integer kernel. One CTA covers 64 columns.
        if (aq && quant.bits == 4 && M >= 8 && N <= 65535 * 64 && N % 16 == 0 && K % quant.block_size == 0
            && (size_t)M * N >= 8192 && (uintptr_t)weights.data % 2 == 0 && (uintptr_t)aq % 4 == 0)
        {
            bool supported;
            if (gemm_weight_mma_available<T>(supported))
                return -1;
            if (supported)
            {
                const int threads_per_block = 128;
                const dim3 blocks_per_grid((M - 1) / 32 + 1, (N - 1) / (16 * (threads_per_block / 32)) + 1);
                gemm_weight_mma_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                    reinterpret_cast<const int*>(aq), factors, weights, out, M, N, K);
                return gemm_cuda_check(cudaGetLastError(), "launch W4A8 tensor product");
            }
        }

        // Quantize once. Tail rows retain global indices for A scales, bias
        // broadcasting and transposed or padded output.
        if (aq && quant.bits == 4 && M >= 4 && M % 4 != 0 && M * N >= 8192)
        {
            const int rows = M / 4 * 4;
            const int ret = gemm_launch_weight_dot<4>(src, weights, out, aq, factors, rows, N, K, quant.bits);
            if (ret != 0)
                return ret;
            return gemm_launch_weight_dot<1>(src, weights, out, aq, factors, M - rows, N, K, quant.bits, rows);
        }
        if (M % 4 == 0 && M * N >= 8192)
            return gemm_launch_weight_dot<4>(src, weights, out, aq, factors, M, N, K, quant.bits);
        return gemm_launch_weight_dot<1>(src, weights, out, aq, factors, M, N, K, quant.bits);
    }

    int gemm_cuda_weight_quantized(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                                   const CudaMat& scales, const CudaMat& input_scales, const GemmWeightQuantization& quant,
                                   int M, int N, int K, bool transA, bool trans_output, int broadcast_type_C,
                                   float alpha, float beta, int quantize_term, const Option& opt)
    {
        gemm_algorithm = "weight_quantized";
        if (opt.use_bf16_storage)
            return gemm_launch_weight_quantized<GemmStorage16<true>>(A, B, C, output, scales, input_scales, quant,
                                                                      M, N, K, transA, trans_output, broadcast_type_C, alpha, beta, quantize_term, opt);
        return gemm_launch_weight_quantized<GemmStorage16<false>>(A, B, C, output, scales, input_scales, quant,
                                                                   M, N, K, transA, trans_output, broadcast_type_C, alpha, beta, quantize_term, opt);
    }
#endif // NCNN_WEIGHT_QUANT

    static bool gemm_autotune_enabled()
    {
        // Set before the first dense Gemm in this process. Default inference
        // never creates events, takes a cache lock or waits for the device.
        static const bool enabled = []() {
            const char* value = getenv("NCNN_CUDA_GEMM_AUTOTUNE");
            return value && value[0] == '1' && value[1] == 0;
        }();
        return enabled;
    }

    enum GemmAlgorithm
    {
        GemmUnselected,
        GemmTuning,
        GemmStrided,
        GemmTile,
        GemmBlas
    };

    struct GemmPlanKey
    {
        int device;
        int M;
        int N;
        int K;
        unsigned int layout;

        bool operator==(const GemmPlanKey& other) const
        {
            return device == other.device && M == other.M && N == other.N && K == other.K && layout == other.layout;
        }
    };

    // Process-local cache for ephemeral layers. Never retain pointers to
    // models, device buffers, allocators, handles or streams.
    class GemmPlanCache
    {
    public:
        GemmAlgorithm lookup(const GemmPlanKey& key, int& slot)
        {
            std::lock_guard<std::mutex> lock(mutex);
            for (int i = 0; i < capacity; i++)
            {
                if (plans[i].algorithm != GemmUnselected && plans[i].key == key)
                    return plans[i].algorithm;
            }

            // Keep pending entries pinned. Concurrent misses for a pending
            // key use the rules, without holding a lock during GPU work.
            for (int i = 0; i < capacity; i++)
            {
                const int index = next;
                next = (next + 1) % capacity;
                if (plans[index].algorithm != GemmTuning)
                {
                    plans[index] = {key, GemmTuning};
                    slot = index;
                    return GemmUnselected;
                }
            }
            return GemmTuning;
        }

        void publish(int slot, GemmAlgorithm algorithm)
        {
            std::lock_guard<std::mutex> lock(mutex);
            plans[slot].algorithm = algorithm;
        }

    private:
        struct Entry
        {
            GemmPlanKey key;
            GemmAlgorithm algorithm;
        };

        enum { capacity = 256 };
        Entry plans[capacity] = {};
        int next = 0;
        std::mutex mutex;
    };

    // Non-owning view of a homogeneous, unpacked product. Only these layouts
    // can be submitted without staging either operand or changing bias rounding.
    struct GemmDense
    {
        const CudaMat& A;
        const CudaMat& B;
        CudaMat& output;
        int M;
        int N;
        int K;
        bool transA;
        bool transB;
        bool trans_output;
        bool bf16;
        float alpha;

        bool can_tile() const
        {
            return !transA && transB && !trans_output && output.elemsize == 2u
                   && M % 32 == 0 && M / 32 <= 65535 && N % 32 == 0 && K % 16 == 0
                   && ((uintptr_t)A.gpu_data | (uintptr_t)B.gpu_data) % 16 == 0;
        }

        bool prefer_blas() const
        {
            // A long reduction can dominate even a single output row. Short
            // reductions benefit from a fused launch until output traffic grows.
            const size_t elements = (size_t)M * N;
            return elements >= 1024 * 1024 || elements * K >= 16 * 1024 * 1024
                   || (K >= 256 && (size_t)(M > N ? M : N) * K >= 256 * 1024);
        }

        int check_blas(int& device, bool& supported) const
        {
            supported = false;
            if (alpha == 0.f || !isfinite(alpha) || ((uintptr_t)A.gpu_data | (uintptr_t)B.gpu_data | (uintptr_t)output.gpu_data) % 16 != 0)
                return 0;
            if (gemm_cuda_check(cudaGetDevice(&device), "query native GEMM device"))
                return -1;

            static thread_local int last_device = -1;
            static thread_local int major = 0;
            if (device != last_device)
            {
                if (gemm_cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "query native GEMM capability"))
                    return -1;
                last_device = device;
            }
            supported = major >= (bf16 ? 8 : 7);
            return 0;
        }

        int blas() const
        {
            cublasHandle_t handle;
            if (gemm_cuda_handle(handle) != 0)
                return -1;
            const cudaDataType_t type = bf16 ? CUDA_R_16BF : CUDA_R_16F;
            const cublasOperation_t opA = transA != trans_output ? CUBLAS_OP_T : CUBLAS_OP_N;
            const cublasOperation_t opB = transB != trans_output ? CUBLAS_OP_T : CUBLAS_OP_N;
            const float zero = 0.f;
            const cublasStatus_t status = cublasGemmEx(handle,
                trans_output ? opA : opB, trans_output ? opB : opA,
                trans_output ? M : N, trans_output ? N : M, K, &alpha,
                trans_output ? A.gpu_data : B.gpu_data, type, trans_output ? A.w : B.w,
                trans_output ? B.gpu_data : A.gpu_data, type, trans_output ? B.w : A.w,
                &zero, output.gpu_data, output.elemsize == 4u ? CUDA_R_32F : type, output.w,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            // A rejected configuration has submitted no product. Never mask
            // execution failures or errors from earlier work on this stream.
            if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH)
                return 1;
            if (gemm_cuda_check_blas(status, "submit native 16-bit GEMM"))
                return -1;
            return gemm_cuda_check(cudaGetLastError(), "launch native 16-bit GEMM");
        }

        int tile() const
        {
            const int threads_per_block = 64;
            const dim3 blocks_per_grid(N / 32, M / 32);
            if (bf16)
                gemm_dense_tile_kernel<GemmStorage16<true> ><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                    A.gpu_data, B.gpu_data, output.gpu_data, N, K, alpha);
            else
                gemm_dense_tile_kernel<GemmStorage16<false> ><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                    A.gpu_data, B.gpu_data, output.gpu_data, N, K, alpha);
            return gemm_cuda_check(cudaGetLastError(), "launch tiled 16-bit product");
        }

        int strided() const
        {
            if (bf16)
                return launch_gemm_narrow<GemmStorage16<true>>(A, B, CudaMat(), output, M, N, K, A.w, B.w, output.w,
                                                              transA, transB, trans_output, -1, alpha, 0.f);
            return launch_gemm_narrow<GemmStorage16<false>>(A, B, CudaMat(), output, M, N, K, A.w, B.w, output.w,
                                                           transA, transB, trans_output, -1, alpha, 0.f);
        }

        GemmAlgorithm rule(bool native) const
        {
            if (native && prefer_blas())
                return GemmBlas;
            return can_tile() && K <= 256 && (size_t)M * N <= 128 * 1024 ? GemmTile : GemmStrided;
        }

        int launch(GemmAlgorithm algorithm) const
        {
            if (algorithm == GemmBlas)
                return blas();
            if (algorithm == GemmTile)
                return tile();
            return strided();
        }

        int measure(cudaEvent_t start, cudaEvent_t end, GemmAlgorithm& winner) const
        {
            // Every candidate overwrites the entire non-aliased output. No
            // bias, temporary FP32 expansion or saved input is needed here.
            const GemmAlgorithm candidates[] = {GemmStrided, GemmBlas, GemmTile};
            const int count = can_tile() ? 3 : 2;
            bool valid[3] = {};
            for (int i = 0; i < count; i++)
            {
                const int ret = launch(candidates[i]);
                if (ret < 0)
                    return ret;
                valid[i] = ret == 0;
            }

            const size_t work = (size_t)M * N * K;
            const int repeats = work < 4 * 1024 * 1024 ? 24 : work < 32 * 1024 * 1024 ? 8 : 1;
            float samples[3][3] = {};
            for (int round = 0; round < 3; round++)
            {
                for (int step = 0; step < count; step++)
                {
                    const int i = (step + round) % count;
                    if (!valid[i])
                        continue;
                    if (gemm_cuda_check(cudaEventRecord(start, cudaStreamLegacy), "record tuning start"))
                        return -1;
                    for (int rep = 0; rep < repeats; rep++)
                    {
                        const int ret = launch(candidates[i]);
                        if (ret < 0)
                            return ret;
                        if (ret != 0)
                        {
                            valid[i] = false;
                            break;
                        }
                    }
                    if (gemm_cuda_check(cudaEventRecord(end, cudaStreamLegacy), "record tuning end")
                        || gemm_cuda_check(cudaEventSynchronize(end), "wait for tuning sample")
                        || gemm_cuda_check(cudaEventElapsedTime(&samples[i][round], start, end), "read tuning sample"))
                        return -1;
                }
                // Avoid two more full passes over a large matrix when the
                // first timed sample already separates the kernels by >4x.
                // Keep all candidates for short or closely matched products.
                if (round == 0 && repeats == 1)
                {
                    float fastest = FLT_MAX;
                    int best = -1;
                    for (int i = 0; i < count; i++)
                    {
                        if (valid[i] && samples[i][0] > 0.f && samples[i][0] < fastest)
                        {
                            best = i;
                            fastest = samples[i][0];
                        }
                    }
                    int remaining = 0;
                    for (int i = 0; i < count; i++)
                    {
                        if (valid[i] && samples[i][0] > 4.f * fastest)
                            valid[i] = false;
                        if (valid[i])
                            remaining++;
                    }
                    if (best >= 0 && remaining == 1)
                    {
                        winner = candidates[best];
                        return 0;
                    }
                }
            }

            float best = FLT_MAX;
            for (int i = 0; i < count; i++)
            {
                const float a = samples[i][0];
                const float b = samples[i][1];
                const float c = samples[i][2];
                const float median = fmaxf(fminf(a, b), fminf(fmaxf(a, b), c));
                if (valid[i] && median > 0.f && median < best)
                {
                    winner = candidates[i];
                    best = median;
                }
            }
            return 0;
        }

        int tune(GemmAlgorithm& winner) const
        {
            cudaEvent_t start = 0;
            cudaEvent_t end = 0;
            if (gemm_cuda_check(cudaEventCreate(&start), "create tuning start event"))
                return -1;
            int ret = gemm_cuda_check(cudaEventCreate(&end), "create tuning end event");
            if (ret == 0)
            {
                ret = measure(start, end, winner);
                if (gemm_cuda_check(cudaEventDestroy(end), "release tuning end event"))
                    ret = -1;
            }
            if (gemm_cuda_check(cudaEventDestroy(start), "release tuning start event"))
                ret = -1;
            return ret;
        }

        int dispatch(const Option& opt) const
        {
            const bool autotune = gemm_autotune_enabled();
            if (!autotune && !transA && transB && !trans_output && output.elemsize == 2u
                && K <= 32 && (size_t)M * N <= 4096)
            {
                const dim3 threads_per_block(32, 4);
                const dim3 blocks_per_grid((N + 3) / 4, M);
                auto kernel = bf16 ? gemm_short_dot_kernel<GemmStorage16<true>> : gemm_short_dot_kernel<GemmStorage16<false>>;
                kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(A.gpu_data, B.gpu_data, output.gpu_data, N, K, alpha);
                gemm_algorithm = "short_dot";
                return gemm_cuda_check(cudaGetLastError(), "launch short dot product");
            }
            if (!autotune && can_tile() && prefer_blas() && K <= 256 && (size_t)M * N <= 128 * 1024 && alpha == 1.f)
            {
                bool mma;
                if (gemm_mma_available(gemm_dense_mma_kernel<false>, mma))
                    return -1;
                if (mma)
                {
                    const dim3 blocks_per_grid(N / 16, M / 16);
                    if (bf16)
                        gemm_dense_mma_kernel<true><<<blocks_per_grid, 64, 0, cudaStreamLegacy>>>(
                            static_cast<const int*>(A.gpu_data), static_cast<const int*>(B.gpu_data),
                            static_cast<GemmStorage16<true>*>(output.gpu_data), N, K);
                    else
                        gemm_dense_mma_kernel<false><<<blocks_per_grid, 64, 0, cudaStreamLegacy>>>(
                            static_cast<const int*>(A.gpu_data), static_cast<const int*>(B.gpu_data),
                            static_cast<GemmStorage16<false>*>(output.gpu_data), N, K);
                    gemm_algorithm = "mma";
                    return gemm_cuda_check(cudaGetLastError(), "launch dense tensor product");
                }
            }
            int device = -1;
            bool native = false;
            if ((autotune || prefer_blas()) && check_blas(device, native))
                return -1;
            GemmAlgorithm algorithm = rule(native);
            if (autotune && native && A.gpu_data != output.gpu_data && B.gpu_data != output.gpu_data)
            {
                // Dense strides follow from M/N/K and the transpose flags.
                // All candidates require 16-byte alignment and zero external
                // workspace. Keep pool policies and larger alignments separate.
                const uintptr_t pointers = (uintptr_t)A.gpu_data | (uintptr_t)B.gpu_data | (uintptr_t)output.gpu_data;
                const unsigned int alignment = (unsigned int)(pointers & -pointers) & 255u;
                const unsigned int layout = transA | (transB << 1) | (trans_output << 2)
                                            | (bf16 << 3) | ((output.elemsize == 4u) << 4)
                                            | (opt.use_local_pool_allocator << 5) | ((opt.workspace_cudaallocator != 0) << 6)
                                            | (alignment << 8);
                const GemmPlanKey key = {device, M, N, K, layout};
                static GemmPlanCache cache;
                int slot = -1;
                const GemmAlgorithm plan = cache.lookup(key, slot);
                if (plan == GemmUnselected)
                {
                    const int ret = tune(algorithm);
                    cache.publish(slot, ret == 0 ? algorithm : GemmUnselected);
                    if (ret != 0)
                        return ret;
                }
                else if (plan != GemmTuning)
                {
                    algorithm = plan;
                }
            }
            const int ret = launch(algorithm);
            return ret == 1 ? launch(rule(false)) : ret;
        }
    };

    int gemm_cuda(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                  int M, int N, int K, bool transA, bool transB, bool trans_output,
                  int broadcast_type_C, float alpha, float beta, const Option& opt)
    {
        gemm_algorithm = "standard";
        // NCNN scales the whole biased sum by alpha. Keep non-unit scales
        // and other layouts on their existing epilogues.
        if (broadcast_type_C == 4 && C.elemsize == 4u && alpha == 1.f && beta == 1.f
            && !transA && transB && !trans_output && A.dims == 2 && B.dims == 2 && output.dims == 2
            && A.w == K && B.w == K && output.w == N && A.elemsize == B.elemsize
            && (A.elemsize == 4u || opt.use_fp16_storage || opt.use_bf16_storage))
        {
            // K preserves ushort4 alignment between rows. A or B may be a view.
            // Shorter dots leave more than a quarter of the warp idle.
            if (M == 1 && A.elemsize == 2u && K >= 96 && K % 4 == 0
                && ((uintptr_t)A.gpu_data | (uintptr_t)B.gpu_data) % 8 == 0)
            {
                const int threads_per_block = K <= 128 ? 32 : 128;
                const int blocks_per_grid = N;
                auto kernel = opt.use_bf16_storage ? gemm_matvec_bias_kernel<GemmStorage16<true>> : gemm_matvec_bias_kernel<GemmStorage16<false>>;
                kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                    static_cast<const ushort4*>(A.gpu_data), static_cast<const ushort4*>(B.gpu_data),
                    static_cast<const float*>(C.gpu_data), output.gpu_data, output.elemsize == 4u, K / 4);
                gemm_algorithm = "matvec_bias";
                return gemm_cuda_check(cudaGetLastError(), "launch 16-bit biased matrix-vector product");
            }
            if (M >= 16 && N >= 16 && K >= 8 && (size_t)M * N * K >= 512 * 1024)
            {
                const int ret = gemm_column_bias(A, B, C, output, M, N, K, opt);
                if (ret != 1)
                    return ret;
            }
        }

        if (A.elemsize != 2u && B.elemsize != 2u && C.elemsize != 2u)
            return gemm_cuda_fp32(A, B, C, output, M, N, K, transA, transB, trans_output, broadcast_type_C, alpha, beta);

        if (!opt.use_bf16_storage && !opt.use_fp16_storage)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  expected FP16 or BF16 storage");
            return -1;
        }

        if (A.elemsize == 2u && B.elemsize == 2u && (output.elemsize == 2u || output.elemsize == 4u)
            && broadcast_type_C < 0 && A.dims == 2 && B.dims == 2 && output.dims == 2
            && A.w == (transA ? M : K) && B.w == (transB ? K : N) && output.w == (trans_output ? M : N)
            && A.h == (transA ? K : M) && B.h == (transB ? N : K) && output.h == (trans_output ? N : M))
        {
            const GemmDense dense = {A, B, output, M, N, K, transA, transB, trans_output, opt.use_bf16_storage, alpha};
            return dense.dispatch(opt);
        }

        // Bound temporary storage to 64 MiB. Padded layouts and bias fusion
        // stay on the strided kernel, which needs no conversion workspace.
        const size_t workspace = (size_t)M * N + (A.elemsize == 2u ? (size_t)M * K : 0)
                                 + (B.elemsize == 2u ? (size_t)K * N : 0);
        if (A.dims == 2 && B.dims == 2 && output.dims == 2 && output.elemsize == 2u && broadcast_type_C < 0
            && (!opt.use_bf16_storage || B.elemsize != 2u)
            && M >= 256 && N >= 256 && K >= 256 && workspace <= 16u * 1024u * 1024u)
        {
            if (opt.use_bf16_storage)
                return gemm_dense_narrow<GemmStorage16<true>>(A, B, output, M, N, K, transA, transB, trans_output, alpha, opt);
            return gemm_dense_narrow<GemmStorage16<false>>(A, B, output, M, N, K, transA, transB, trans_output, alpha, opt);
        }

        const int stride_A = A.dims == 3 ? (int)A.cstep : A.w;
        const int stride_B = B.dims == 3 ? (int)B.cstep : B.w;
        const int stride_out = output.dims == 3 ? (int)output.cstep : output.w;
        if (opt.use_bf16_storage)
            return launch_gemm_narrow<GemmStorage16<true>>(A, B, C, output, M, N, K, stride_A, stride_B, stride_out,
                                                          transA, transB, trans_output, broadcast_type_C, alpha, beta);
        return launch_gemm_narrow<GemmStorage16<false>>(A, B, C, output, M, N, K, stride_A, stride_B, stride_out,
                                                       transA, transB, trans_output, broadcast_type_C, alpha, beta);
    }
} // namespace ncnn

#endif // NCNN_CUDA
