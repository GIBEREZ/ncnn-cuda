// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <limits.h>

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ncnn {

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
            bits = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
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

    static int gemm_cuda_handle(cublasHandle_t& handle)
    {
        static thread_local GemmCudaBlas blas;
        return blas.get(handle);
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

#if NCNN_INT8
    static __device__ __forceinline__ float gemm_warp_max(float value)
    {
        for (int offset = 16; offset; offset >>= 1)
            value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
        return value;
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

        __device__ __forceinline__ void store(int sum, int i, int j, int N, float descale) const
        {
            float value = __fmul_rn((float)sum, descale);
            if (broadcast >= 0)
                value += beta * gemm_cuda_bias(C, broadcast, i, j, N);
            value *= alpha;
            const size_t index = transpose ? (size_t)j * stride + i : (size_t)i * stride + j;
            if (narrow)
                static_cast<T*>(data)[index] = value;
            else
                static_cast<float*>(data)[index] = value;
        }
    };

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
        for (int j = threadIdx.x / 32; j < N; j += blockDim.x / 32)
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
            gemm_small_int8_kernel<<<M, threads_per_block, 0, cudaStreamLegacy>>>(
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
        const bool use_blas = packed_dot && M >= 4 && N % 4 == 0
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
        gemm_quantize_int8_kernel<<<M, threads_per_block, 0, cudaStreamLegacy>>>(
            a, aq, scales, K, transA ? 1 : a_stride, transA ? a_stride : 1, B_scale);
        if (gemm_cuda_check(cudaGetLastError(), "quantize INT8 activations"))
            return -1;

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
        if (opt.use_bf16_storage)
            return gemm_launch_int8<GemmStorage16<true>>(A, B, C, output, M, N, K, transA, transB, trans_output,
                                                         broadcast_type_C, alpha, beta, B_scale, opt);
        return gemm_launch_int8<GemmStorage16<false>>(A, B, C, output, M, N, K, transA, transB, trans_output,
                                                      broadcast_type_C, alpha, beta, B_scale, opt);
    }
#endif // NCNN_INT8

    int gemm_cuda(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                  int M, int N, int K, bool transA, bool transB, bool trans_output,
                  int broadcast_type_C, float alpha, float beta, const Option& opt)
    {
        if (A.elemsize != 2u && B.elemsize != 2u && C.elemsize != 2u)
            return gemm_cuda_fp32(A, B, C, output, M, N, K, transA, transB, trans_output, broadcast_type_C, alpha, beta);

        if (!opt.use_bf16_storage && !opt.use_fp16_storage)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  expected FP16 or BF16 storage");
            return -1;
        }

        // Bound temporary storage to 64 MiB. Padded layouts and bias fusion
        // stay on the strided kernel, which needs no conversion workspace.
        const size_t workspace = (size_t)M * N + (A.elemsize == 2u ? (size_t)M * K : 0)
                                 + (B.elemsize == 2u ? (size_t)K * N : 0);
        if (A.dims == 2 && B.dims == 2 && output.dims == 2 && output.elemsize == 2u && broadcast_type_C < 0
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
