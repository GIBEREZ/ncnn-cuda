// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gemm_cuda.h"

#if NCNN_CUDA

#include "command.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <limits.h>
#include <stdint.h>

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

    static int gemm_cuda_handle(CudaCompute& cmd, cublasHandle_t& handle)
    {
        const int ret = cmd.get_cublas_handle(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
        if (ret != 0)
            NCNN_LOGE("  *  CUDA Gemm forward failed  get cuBLAS handle returned %d", ret);
        return ret;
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

    // Query device capabilities once per device change, independent of shape.
    static int gemm_device_sm(int device, int& sm)
    {
        static thread_local int last_device = -1;
        static thread_local int capability = 0;
        if (last_device != device)
        {
            int major, minor;
            if (gemm_cuda_check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "query device major")
                || gemm_cuda_check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "query device minor"))
                return -1;
            capability = major * 10 + minor;
            last_device = device;
        }
        sm = capability;
        return 0;
    }

    // Offline choices for SM 8.9. Lt algorithm IDs are version-specific.
    // Use the library default for other devices, releases and layouts.
    static int gemm_lt_tile(cublasLtHandle_t handle, int device, cublasLtMatmulDesc_t op,
                            cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t d,
                            cudaDataType_t type, int id, int tile, int stages, cublasLtMatmulAlgo_t& algo)
    {
        if (cublasLtGetVersion() != 130501)
            return 1;

        int sm;
        if (gemm_device_sm(device, sm))
            return -1;
        if (sm != 89)
            return 1;

        cublasLtMatmulHeuristicResult_t result;
        cublasStatus_t status = cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, type, type, type, type, id, &algo);
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile));
        if (status == CUBLAS_STATUS_SUCCESS && stages != CUBLASLT_MATMUL_STAGES_UNDEFINED)
            status = cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages));
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasLtMatmulAlgoCheck(handle, op, b, a, d, d, &algo, &result);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH || status == CUBLAS_STATUS_INVALID_VALUE)
            return 1;
        if (gemm_cuda_check_blas(status, "configure dense Lt tile"))
            return -1;
        return result.workspaceSize == 0 ? 0 : 1;
    }

    // Dense products use the library's zero-workspace path. The caller
    // falls back to GemmEx when the layout is not supported.
    static int gemm_dense_lt(CudaCompute& cmd, cudaStream_t stream, const CudaMat& A, const CudaMat& B, CudaMat& output,
                             int M, int N, int K, bool transA, bool transB, float alpha, cudaDataType_t type, int device)
    {
        cublasLtHandle_t handle;
        const int ret = cmd.get_cublaslt_handle(handle);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  get_cublaslt_handle returned %d", ret);
            return ret;
        }

        // The dense layout is determined by the dimensions and transposes.
        // Cache only host descriptors and the checked zero-workspace tile.
        // All addresses, scales, the handle and the stream come from this call.
        struct DensePlan
        {
            int device = -1;
            int m, n, k;
            bool trans_a, trans_b;
            cudaDataType_t type;
            cublasLtMatmulDescOpaque_t op;
            cublasLtMatrixLayoutOpaque_t a, b, d;
            cublasLtMatmulAlgo_t algo;
            bool use_algo;
        };
        static thread_local DensePlan plan;
        const bool square = M == N && N == K;
        cublasLtMatrixLayout_t layout_a = square ? &plan.d : &plan.a;
        cublasLtMatrixLayout_t layout_b = square ? &plan.d : &plan.b;
        if (plan.device != device || plan.type != type || plan.m != M || plan.n != N || plan.k != K
            || plan.trans_a != transA || plan.trans_b != transB)
        {
            // Never reuse partially initialized descriptors after an error.
            plan.device = -1;
            const cublasOperation_t opA = transA ? CUBLAS_OP_T : CUBLAS_OP_N;
            const cublasOperation_t opB = transB ? CUBLAS_OP_T : CUBLAS_OP_N;
            if (gemm_cuda_check_blas(cublasLtMatmulDescInit(&plan.op, CUBLAS_COMPUTE_32F, CUDA_R_32F), "describe dense product")
                || (transB && gemm_cuda_check_blas(cublasLtMatmulDescSetAttribute(&plan.op, CUBLASLT_MATMUL_DESC_TRANSA, &opB, sizeof(opB)), "set dense B transpose"))
                || (transA && gemm_cuda_check_blas(cublasLtMatmulDescSetAttribute(&plan.op, CUBLASLT_MATMUL_DESC_TRANSB, &opA, sizeof(opA)), "set dense A transpose"))
                || (!square && gemm_cuda_check_blas(cublasLtMatrixLayoutInit(&plan.a, type, A.w, A.h, A.w), "describe dense A"))
                || (!square && gemm_cuda_check_blas(cublasLtMatrixLayoutInit(&plan.b, type, B.w, B.h, B.w), "describe dense B"))
                || gemm_cuda_check_blas(cublasLtMatrixLayoutInit(&plan.d, type, N, M, N), "describe dense output"))
                return -1;

            const size_t elements = (size_t)M * N;
            int configured = 1;
            if (type == CUDA_R_32F && !transA && M % 32 == 0 && N % 32 == 0 && K % 32 == 0
                && elements <= 512 * 1024 && K <= 512)
            {
                // Smaller tiles keep enough blocks in flight for short products.
                const int tile = elements <= 128 * 1024 ? CUBLASLT_MATMUL_TILE_32x32 : CUBLASLT_MATMUL_TILE_128x32;
                configured = gemm_lt_tile(handle, device, &plan.op, layout_a, layout_b, &plan.d, type, 1, tile, CUBLASLT_MATMUL_STAGES_UNDEFINED, plan.algo);
            }
            else if (type == CUDA_R_32F && !transA && !transB && K > 1024)
            {
                // A deep reduction with a large grid can keep the SMs busy
                // without a split-K reduction or any scratch allocation.
                configured = gemm_lt_tile(handle, device, &plan.op, layout_a, layout_b, &plan.d, type, 20,
                                          CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_8x5, plan.algo);
            }
            else if (type == CUDA_R_16BF && !transA && M % 64 == 0 && N % 128 == 0 && K % 32 == 0)
            {
                // Lt sees B first. Deep NT reductions favor a longer row.
                // For wide projections with fewer rows, double the number
                // of columns per tile to increase reuse of the input panel.
                if (transB && N / 4 >= M && elements >= 1024 * 1024 && K >= 4096)
                    configured = gemm_lt_tile(handle, device, &plan.op, layout_a, layout_b, &plan.d, type, 6, CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_32x6, plan.algo);
                else if (transB && N / 4 >= M && elements >= 1024 * 1024 && elements < 4 * 1024 * 1024)
                    configured = gemm_lt_tile(handle, device, &plan.op, layout_a, layout_b, &plan.d, type, 30, CUBLASLT_MATMUL_TILE_64x128, CUBLASLT_MATMUL_STAGES_UNDEFINED, plan.algo);
                else if (M % 128 == 0 && elements >= 4 * 1024 * 1024 && K >= 1024)
                    configured = gemm_lt_tile(handle, device, &plan.op, layout_a, layout_b, &plan.d, type, 6, CUBLASLT_MATMUL_TILE_64x128, CUBLASLT_MATMUL_STAGES_32x6, plan.algo);
            }
            else if (type == CUDA_R_16BF && transA && !transB && M % 64 == 0 && N % 128 == 0 && K % 32 == 0
                     && elements >= 4 * 1024 * 1024 && K >= 512 && K <= 2048)
            {
                configured = gemm_lt_tile(handle, device, &plan.op, layout_a, layout_b, &plan.d, type, 30,
                                          CUBLASLT_MATMUL_TILE_128x64, CUBLASLT_MATMUL_STAGES_UNDEFINED, plan.algo);
            }
            if (configured < 0)
                return configured;

            plan.m = M;
            plan.n = N;
            plan.k = K;
            plan.trans_a = transA;
            plan.trans_b = transB;
            plan.type = type;
            plan.use_algo = configured == 0;
            plan.device = device;
        }

        if (type == CUDA_R_32F && K > 1024 && !plan.use_algo)
            return 1;

        const float zero = 0.f;
        const cublasStatus_t status = cublasLtMatmul(handle, &plan.op, &alpha, B.gpu_data, layout_b, A.gpu_data, layout_a,
                                                    &zero, output.gpu_data, &plan.d, output.gpu_data, &plan.d,
                                                    plan.use_algo ? &plan.algo : 0, 0, 0, stream);
        if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH)
            return 1;
        if (gemm_cuda_check_blas(status, "submit dense Lt product"))
            return -1;
        gemm_algorithm = type == CUDA_R_32F ? "lt_fp32" : type == CUDA_R_16BF ? "lt_bf16" : "lt_fp16";
        return gemm_cuda_check(cudaGetLastError(), "launch dense Lt product");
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

    // Only an optional scratch allocation may fall back to a fused kernel.
    // Do not hide an earlier execution error on the same stream.
    static int gemm_optional_workspace_error()
    {
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess && status != cudaErrorMemoryAllocation)
            return gemm_cuda_check(status, "allocate optional GEMM workspace");
        return 1;
    }

    // In column-major order, each column of B^T * A^T uses the same
    // N-element bias. A zero leading dimension broadcasts it without a copy.
    static int gemm_column_bias(CudaCompute& cmd, cudaStream_t stream, const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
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
            scratch.create(N, tile, (size_t)4u, allocator);
            if (scratch.empty())
                return gemm_optional_workspace_error();
        }

        cublasLtHandle_t handle;
        if (cmd.get_cublaslt_handle(handle))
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
                                                        C.gpu_data, &c, product, &d, 0, 0, 0, stream);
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
                    gemm_store_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                        product, static_cast<GemmStorage16<true>*>(output.gpu_data) + (size_t)start * N, count);
                else
                    gemm_store_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                        product, static_cast<GemmStorage16<false>*>(output.gpu_data) + (size_t)start * N, count);
                if (gemm_cuda_check(cudaGetLastError(), "store biased product"))
                    return -1;
            }
        }
        gemm_algorithm = narrow ? (opt.use_bf16_storage ? "lt_bf16_bias" : "lt_fp16_bias") : "lt_fp32_bias";
        return 0;
    }

    // Dense FP32.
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
        #pragma unroll 4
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

    // In a short A^T * B product, each warp covers four rows and 32 columns.
    // Broadcast one contiguous A vector and reuse each B value four times.
    static __global__ void gemm_tn_fp32_kernel(const float4* A, const float* B, float* output,
                                               int groups, int N, int K, float alpha)
    {
        const int group = blockIdx.y * 4 + threadIdx.y;
        const int col = blockIdx.x * 32 + threadIdx.x;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll 4
        for (int k = 0; k < K; k++)
        {
            const float4 a = A[k * groups + group];
            const float b = B[k * N + col];
            sum.x += a.x * b;
            sum.y += a.y * b;
            sum.z += a.z * b;
            sum.w += a.w * b;
        }

        float* dst = output + group * 4 * N + col;
        dst[0] = alpha * sum.x;
        dst[N] = alpha * sum.y;
        dst[2 * N] = alpha * sum.z;
        dst[3 * N] = alpha * sum.w;
    }

    // Two contiguous activation rows and four weight rows per warp. Reuse
    // each float4 load across the other operand without block-wide barriers.
    static __global__ void gemm_nt_fp32_kernel(const float4* A, const float4* B, float* output, int N, int width)
    {
        const int row = blockIdx.y * 2;
        const int col = (blockIdx.x * 4 + threadIdx.y) * 4;
        if (col >= N)
            return;

        float sums[2][4] = {};
        for (int k = threadIdx.x; k < width; k += 32)
        {
            const float4 a[2] = {A[row * width + k], A[(row + 1) * width + k]};
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                const float4 b = B[(col + j) * width + k];
                #pragma unroll
                for (int i = 0; i < 2; i++)
                {
                    sums[i][j] += a[i].x * b.x;
                    sums[i][j] += a[i].y * b.y;
                    sums[i][j] += a[i].z * b.z;
                    sums[i][j] += a[i].w * b.w;
                }
            }
        }

        #pragma unroll
        for (int i = 0; i < 2; i++)
        {
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                float sum = sums[i][j];
                #pragma unroll
                for (int d = 16; d; d /= 2)
                    sum += __shfl_down_sync(0xffffffffu, sum, d);
                if (threadIdx.x == 0)
                    output[(row + i) * N + col + j] = sum;
            }
        }
    }

    // Each thread computes a 2x2 fragment of a 16x32 tile. A and B
    // are prefetched in vectors, then reused in K-major shared tiles.
    template<bool transB>
    static __global__ void gemm_tile_fp32_kernel(const float4* A, const float4* B, float* output, int N, int K, float alpha)
    {
        __shared__ float left[16][18];
        __shared__ float right[16][34];
        const int tid = threadIdx.x;
        const int row = blockIdx.y * 16;
        const int col = blockIdx.x * 32;
        const int x = tid % 16;
        const int y = tid / 16;
        const int line = tid / 4;
        const int offset = tid % 4 * 4;
        B += transB ? (size_t)(col + line) * (K / 4) + tid % 4 : (size_t)(tid / 8) * (N / 4) + col / 4 + tid % 8;
        A += (size_t)(row + line % 16) * (K / 4) + tid % 4;
        float4 a = *A;
        float4 b = *B;
        float sum[2][2] = {};
        for (int k = 0; k < K; k += 16)
        {
            if (line < 16)
            {
                left[offset][line] = a.x;
                left[offset + 1][line] = a.y;
                left[offset + 2][line] = a.z;
                left[offset + 3][line] = a.w;
            }
            if (transB)
            {
                right[offset][line] = b.x;
                right[offset + 1][line] = b.y;
                right[offset + 2][line] = b.z;
                right[offset + 3][line] = b.w;
            }
            else
            {
                const int r = tid / 8;
                const int c = tid % 8 * 4;
                right[r][c] = b.x;
                right[r][c + 1] = b.y;
                right[r][c + 2] = b.z;
                right[r][c + 3] = b.w;
            }
            __syncthreads();
            if (k + 16 < K)
            {
                a = A[(k + 16) / 4];
                b = B[transB ? (k + 16) / 4 : (size_t)(k + 16) * (N / 4)];
            }

            #pragma unroll
            for (int t = 0; t < 16; t++)
            {
                #pragma unroll
                for (int i = 0; i < 2; i++)
                {
                    #pragma unroll
                    for (int j = 0; j < 2; j++)
                        sum[i][j] += left[t][y + 8 * i] * right[t][x + 16 * j];
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int i = 0; i < 2; i++)
        {
            #pragma unroll
            for (int j = 0; j < 2; j++)
                output[(size_t)(row + y + 8 * i) * N + col + x + 16 * j] = alpha * sum[i][j];
        }
    }

    static int gemm_cuda_fp32(CudaCompute& cmd, cudaStream_t stream, const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                              int M, int N, int K, bool transA, bool transB, bool trans_output,
                              int broadcast_type_C, float alpha, float beta)
    {
        const int stride_A = A.dims == 3 ? (int)A.cstep : A.w;
        const int stride_B = B.dims == 3 ? (int)B.cstep : B.w;
        const int stride_out = output.dims == 3 ? (int)output.cstep : output.w;

        // For small products, a fused kernel avoids cuBLAS submission and
        // writes the requested output layout and bias in one pass.
        const int total = M * N;
        // For A^T * B, lanes share an A element and read adjacent B values.
        // This also keeps short reductions efficient on a larger output grid.
        const bool short_tn = transA && !transB && !trans_output && broadcast_type_C < 0 && total <= 128 * 1024;
        const bool small = K <= 64 && (total <= 4096 || short_tn);
        const bool dense = broadcast_type_C < 0 && !trans_output && alpha != 0.f && A.dims == 2 && B.dims == 2 && output.dims == 2
                           && ((uintptr_t)A.gpu_data | (uintptr_t)B.gpu_data | (uintptr_t)output.gpu_data) % 16 == 0;
        const bool nt = dense && !transA && transB && alpha == 1.f && M % 2 == 0 && N % 4 == 0
                        && K >= 128 && K % 128 == 0 && K <= 512 && M <= 64 && total <= 32768;

        if (small && dense && short_tn && M % 16 == 0 && N % 32 == 0 && total >= 16 * 1024)
        {
            const dim3 threads_per_block(32, 4);
            const dim3 blocks_per_grid(N / 32, M / 16);
            gemm_tn_fp32_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float4*>(A.gpu_data), static_cast<const float*>(B.gpu_data),
                static_cast<float*>(output.gpu_data), M / 4, N, K, alpha);
            gemm_algorithm = "tile";
            return gemm_cuda_check(cudaGetLastError(), "launch tiled FP32 TN product");
        }
        if (small)
        {
            const unsigned int threads_per_block = 128;
            const unsigned int blocks_per_grid = ((unsigned int)total + threads_per_block - 1) / threads_per_block;
            gemm_small_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float*>(A.gpu_data), static_cast<const float*>(B.gpu_data),
                static_cast<const float*>(C.gpu_data), static_cast<float*>(output.gpu_data),
                total, output.w, N, K, transA ? 1 : stride_A, transA ? stride_A : 1,
                transB ? stride_B : 1, transB ? 1 : stride_B, stride_out, trans_output,
                broadcast_type_C, alpha, beta);
            return gemm_cuda_check(cudaGetLastError(), "launch fused small GEMM");
        }
        if (nt)
        {
            const dim3 threads_per_block(32, 4);
            const dim3 blocks_per_grid((N + 15) / 16, M / 2);
            gemm_nt_fp32_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float4*>(A.gpu_data), static_cast<const float4*>(B.gpu_data),
                static_cast<float*>(output.gpu_data), N, K / 4);
            gemm_algorithm = "nt_fp32";
            return gemm_cuda_check(cudaGetLastError(), "launch FP32 NT product");
        }
        if (dense && !transA && M % 16 == 0 && N % 32 == 0 && K % 16 == 0
            && K >= 64 && K <= 192 && total <= 32 * 1024)
        {
            const dim3 blocks_per_grid(N / 32, M / 16);
            const unsigned int threads_per_block = 128;
            const auto kernel = transB ? gemm_tile_fp32_kernel<true> : gemm_tile_fp32_kernel<false>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float4*>(A.gpu_data), static_cast<const float4*>(B.gpu_data),
                static_cast<float*>(output.gpu_data), N, K, alpha);
            gemm_algorithm = "tile";
            return gemm_cuda_check(cudaGetLastError(), "launch tiled FP32 product");
        }

        // Most deep reductions benefit from cuBLAS split-K. For a large
        // aligned NN grid, first try the architecture-specific Lt tile.
        const bool large_nn = !transA && !transB && total >= 8 * 1024 * 1024
                              && M % 128 == 0 && N % 128 == 0 && K % 128 == 0;
        if (dense && M >= 128 && N >= 128 && K >= 128 && (K <= 1024 || large_nn))
        {
            int device;
            if (gemm_cuda_check(cudaGetDevice(&device), "query dense device"))
                return -1;
            const int ret = gemm_dense_lt(cmd, stream, A, B, output, M, N, K, transA, transB, alpha, CUDA_R_32F, device);
            if (ret != 1)
                return ret;
        }

        cublasHandle_t handle;
        const int ret = gemm_cuda_handle(cmd, handle);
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
            gemm_epilogue_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float*>(C.gpu_data), static_cast<float*>(output.gpu_data), total, output.w, N,
                stride_out, trans_output, broadcast_type_C, alpha, beta);
            return gemm_cuda_check(cudaGetLastError(), "launch GEMM epilogue");
        }
        return 0;
    }

    // Dense FP16 and BF16. Mixed operands use the strided or expanded FP32 path.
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
    static int gemm_launch_strided(cudaStream_t stream, const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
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
            gemm_narrow_kernel<1><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                a, b, c, output.gpu_data, output.elemsize == 4u, M, N, K, tiles_n, stride_A, stride_B,
                stride_out, transA, transB, trans_output, broadcast, alpha, beta);
        else
            gemm_narrow_kernel<4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                a, b, c, output.gpu_data, output.elemsize == 4u, M, N, K, tiles_n, stride_A, stride_B,
                stride_out, transA, transB, trans_output, broadcast, alpha, beta);
        return gemm_cuda_check(cudaGetLastError(), "launch FP32-accumulating 16-bit GEMM");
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

    // Expand both dense 16-bit operands in one launch. An FP32 operand
    // aliases its input with a zero conversion count. cuBLAS stays FP32.
    template<typename T>
    static int gemm_expand_and_multiply(CudaCompute& cmd, cudaStream_t stream, const CudaMat& A, const CudaMat& B, CudaMat& output, int M, int N, int K,
                                 bool transA, bool transB, bool trans_output, float alpha, const Option& opt)
    {
        CudaAllocator* allocator = opt.workspace_cudaallocator;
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
        gemm_expand_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(A.gpu_data), static_cast<const T*>(B.gpu_data),
            static_cast<float*>(a.gpu_data), static_cast<float*>(b.gpu_data), count_A, count_B);
        int ret = gemm_cuda_check(cudaGetLastError(), "expand 16-bit operands");
        if (ret)
            return ret;

        ret = gemm_cuda_fp32(cmd, stream, a, b, CudaMat(), product, M, N, K, transA, transB, trans_output, -1, alpha, 0.f);
        if (ret)
            return ret;
        const int count = M * N;
        blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
        gemm_store_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(product.gpu_data), static_cast<T*>(output.gpu_data), count);
        return gemm_cuda_check(cudaGetLastError(), "store 16-bit product");
    }

    // In A^T * B the two halves of an MMA register come from adjacent
    // rows. K is even, so the last tile needs only whole-pair padding.
    static __device__ __forceinline__ int gemm_tn_pair(const unsigned short* p, int stride, int k, int K)
    {
        if (k >= K)
            return 0;
        const unsigned int lo = p[k * stride];
        const unsigned int hi = p[(k + 1) * stride];
        return lo | (hi << 16);
    }

    // A warp produces one 16 x 8 output fragment with FP32 accumulation.
    template<bool bf16, bool tail = false, bool tn = false>
    static __global__ void gemm_dense_mma_kernel(const int* A, const int* B, GemmStorage16<bf16>* output, int M, int N, int K)
    {
#if __CUDA_ARCH__ >= 800
        const int lane = threadIdx.x & 31;
        const int i = blockIdx.y * 16 + lane / 4;
        const int j = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * 8;
        const int t = lane & 3;
        float d[4] = {};
        #pragma unroll 4
        for (int k = 0; k < K / 2; k += 8)
        {
            int a0, a1, a2, a3, b0, b1;
            if (tn)
            {
                const unsigned short* a = reinterpret_cast<const unsigned short*>(A) + i;
                const unsigned short* b = reinterpret_cast<const unsigned short*>(B) + j + lane / 4;
                const int row = (k + t) * 2;
                a0 = gemm_tn_pair(a, M, row, K);
                a1 = gemm_tn_pair(a + 8, M, row, K);
                a2 = gemm_tn_pair(a, M, row + 8, K);
                a3 = gemm_tn_pair(a + 8, M, row + 8, K);
                b0 = gemm_tn_pair(b, N, row, K);
                b1 = gemm_tn_pair(b, N, row + 8, K);
            }
            else
            {
                // Missing rows still participate in the MMA. Discard only
                // their output fragments so the entire warp stays active.
                const int* a = A + (tail && i >= M ? 0 : i) * (K / 2) + t;
                const int* a1row = tail && i + 8 >= M ? A + t : a + 4 * K;
                const int* b = B + (j + lane / 4) * (K / 2) + t;
                a0 = a[k];
                a1 = a1row[k];
                a2 = a[k + 4];
                a3 = a1row[k + 4];
                b0 = b[k];
                b1 = b[k + 4];
            }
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
        // Each lane owns adjacent columns. Pack them with the same native
        // round-to-nearest-even conversion as the scalar MMA epilogue.
        #pragma unroll
        for (int r = 0; r < 2; r++)
        {
            const int row = i + r * 8;
            if (tail && row >= M)
                continue;
            unsigned int bits;
            if (bf16)
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(d[r * 2 + 1]), "f"(d[r * 2]));
            else
                asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(d[r * 2 + 1]), "f"(d[r * 2]));
            reinterpret_cast<unsigned int*>(output)[row * (N / 2) + j / 2 + t] = bits;
        }
#endif
    }

    // Non-owning view of a homogeneous, unpacked product. Only these layouts
    // can be submitted without staging either operand or changing bias rounding.
    struct GemmDense16
    {
        CudaCompute& cmd;
        cudaStream_t stream;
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
            return (transA && !transB && M % 8 == 0 && N % 8 == 0 && elements >= 32768 && K >= 32)
                   || elements >= 1024 * 1024 || elements * K >= 16 * 1024 * 1024
                   || (K >= 256 && (size_t)(M > N ? M : N) * K >= 256 * 1024);
        }

        int check_blas(int& device, bool& supported) const
        {
            supported = false;
            if (alpha == 0.f || !isfinite(alpha) || ((uintptr_t)A.gpu_data | (uintptr_t)B.gpu_data | (uintptr_t)output.gpu_data) % 16 != 0)
                return 0;
            if (gemm_cuda_check(cudaGetDevice(&device), "query native GEMM device"))
                return -1;

            int sm;
            if (gemm_device_sm(device, sm))
                return -1;
            supported = sm >= (bf16 ? 80 : 70);
            return 0;
        }

        int blas() const
        {
            cublasHandle_t handle;
            if (gemm_cuda_handle(cmd, handle) != 0)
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
                gemm_dense_tile_kernel<GemmStorage16<true> ><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    A.gpu_data, B.gpu_data, output.gpu_data, N, K, alpha);
            else
                gemm_dense_tile_kernel<GemmStorage16<false> ><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    A.gpu_data, B.gpu_data, output.gpu_data, N, K, alpha);
            return gemm_cuda_check(cudaGetLastError(), "launch tiled 16-bit product");
        }

        int strided() const
        {
            if (bf16)
                return gemm_launch_strided<GemmStorage16<true>>(stream, A, B, CudaMat(), output, M, N, K, A.w, B.w, output.w,
                                                              transA, transB, trans_output, -1, alpha, 0.f);
            return gemm_launch_strided<GemmStorage16<false>>(stream, A, B, CudaMat(), output, M, N, K, A.w, B.w, output.w,
                                                           transA, transB, trans_output, -1, alpha, 0.f);
        }

        bool can_lt() const
        {
            return !trans_output && output.elemsize == 2u && M >= 8 && N >= 32 && K >= 32
                   && (!transB || K % 16 == 0);
        }

        template<bool is_bf16>
        int mma() const
        {
            const dim3 blocks_per_grid(N / 16, (M + 15) / 16);
            auto kernel = M % 16 ? gemm_dense_mma_kernel<is_bf16, true> : gemm_dense_mma_kernel<is_bf16>;
            if (transA)
                kernel = gemm_dense_mma_kernel<is_bf16, false, true>;
            kernel<<<blocks_per_grid, 64, 0, stream>>>(
                static_cast<const int*>(A.gpu_data), static_cast<const int*>(B.gpu_data),
                static_cast<GemmStorage16<is_bf16>*>(output.gpu_data), M, N, K);
            gemm_algorithm = "mma";
            return gemm_cuda_check(cudaGetLastError(), "launch dense tensor product");
        }

        int try_mma() const
        {
            bool supported;
            if (gemm_mma_available(gemm_dense_mma_kernel<false>, supported))
                return -1;
            if (!supported)
                return 1;
            return bf16 ? mma<true>() : mma<false>();
        }

        int dispatch() const
        {
            // Short dots and small tensor products avoid library setup.
            const bool nt = !transA && transB && !trans_output && output.elemsize == 2u;
            if (nt && K <= 32 && (size_t)M * N <= 4096)
            {
                const dim3 threads_per_block(32, 4);
                const dim3 blocks_per_grid((N + 3) / 4, M);
                auto kernel = bf16 ? gemm_short_dot_kernel<GemmStorage16<true>> : gemm_short_dot_kernel<GemmStorage16<false>>;
                kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(A.gpu_data, B.gpu_data, output.gpu_data, N, K, alpha);
                gemm_algorithm = "short_dot";
                return gemm_cuda_check(cudaGetLastError(), "launch short dot product");
            }

            if (nt && alpha == 1.f && N % 16 == 0 && K % 16 == 0 && K <= 256 && (size_t)M * N <= 128 * 1024
                && ((uintptr_t)A.gpu_data | (uintptr_t)B.gpu_data | (uintptr_t)output.gpu_data) % alignof(int) == 0)
            {
                const int ret = try_mma();
                if (ret != 1)
                    return ret;
            }

            int device = -1;
            bool native = false;
            if (prefer_blas() && check_blas(device, native))
                return -1;
            if (native)
            {
                // Only replace native TN products. Smaller strided products use
                // NCNN's BF16 tie rule instead of the native round-to-even rule.
                if (transA && !transB && !trans_output && output.elemsize == 2u && alpha == 1.f
                    && M % 16 == 0 && N % 16 == 0 && K % 2 == 0 && K >= 32 && K <= 128 && (size_t)M * N <= 128 * 1024)
                {
                    const int ret = try_mma();
                    if (ret != 1)
                        return ret;
                }

                if (can_lt())
                {
                    const int ret = gemm_dense_lt(cmd, stream, A, B, output, M, N, K, transA, transB, alpha, bf16 ? CUDA_R_16BF : CUDA_R_16F, device);
                    if (ret != 1)
                        return ret;
                }
                gemm_algorithm = "blas";
                const int ret = blas();
                if (ret != 1)
                    return ret;
            }

            if (can_tile() && K <= 256 && (size_t)M * N <= 128 * 1024)
            {
                gemm_algorithm = "tile";
                return tile();
            }
            gemm_algorithm = "strided";
            return strided();
        }
    };

    int gemm_cuda(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                  int M, int N, int K, bool transA, bool transB, bool trans_output,
                  int broadcast_type_C, float alpha, float beta, bool bf16, CudaCompute& cmd, const Option& options)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        Option opt = options;
        if (!opt.workspace_cudaallocator)
            opt.workspace_cudaallocator = cmd.blob_allocator();
        opt.use_bf16_storage = bf16;
        opt.use_fp16_storage = !bf16 && (options.use_fp16_storage || A.elemsize == 2u || B.elemsize == 2u);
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
                kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    static_cast<const ushort4*>(A.gpu_data), static_cast<const ushort4*>(B.gpu_data),
                    static_cast<const float*>(C.gpu_data), output.gpu_data, output.elemsize == 4u, K / 4);
                gemm_algorithm = "matvec_bias";
                return gemm_cuda_check(cudaGetLastError(), "launch 16-bit biased matrix-vector product");
            }
            if (M >= 16 && N >= 16 && K >= 8 && (size_t)M * N * K >= 512 * 1024)
            {
                const int ret = gemm_column_bias(cmd, stream, A, B, C, output, M, N, K, opt);
                if (ret != 1)
                    return ret;
            }
        }

        if (A.elemsize != 2u && B.elemsize != 2u && C.elemsize != 2u)
            return gemm_cuda_fp32(cmd, stream, A, B, C, output, M, N, K, transA, transB, trans_output, broadcast_type_C, alpha, beta);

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
            const GemmDense16 dense = {cmd, stream, A, B, output, M, N, K, transA, transB, trans_output, opt.use_bf16_storage, alpha};
            return dense.dispatch();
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
                return gemm_expand_and_multiply<GemmStorage16<true>>(cmd, stream, A, B, output, M, N, K, transA, transB, trans_output, alpha, opt);
            return gemm_expand_and_multiply<GemmStorage16<false>>(cmd, stream, A, B, output, M, N, K, transA, transB, trans_output, alpha, opt);
        }

        const int stride_A = A.dims == 3 ? (int)A.cstep : A.w;
        const int stride_B = B.dims == 3 ? (int)B.cstep : B.w;
        const int stride_out = output.dims == 3 ? (int)output.cstep : output.w;
        if (opt.use_bf16_storage)
            return gemm_launch_strided<GemmStorage16<true>>(stream, A, B, C, output, M, N, K, stride_A, stride_B, stride_out,
                                                          transA, transB, trans_output, broadcast_type_C, alpha, beta);
        return gemm_launch_strided<GemmStorage16<false>>(stream, A, B, C, output, M, N, K, stride_A, stride_B, stride_out,
                                                       transA, transB, trans_output, broadcast_type_C, alpha, beta);
    }

    // Quantized weights share the FP32 scale, bias and output conversion.
    static __device__ __forceinline__ float gemm_warp_max(float value)
    {
        for (int offset = 16; offset; offset >>= 1)
            value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
        return value;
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

    // Traditional W8A8 (18=2), with one scale for the entire B matrix.
#if NCNN_INT8
    // B uses one scale over the entire logical matrix. Limit the number
    // of partials to one CTA's worth, and never read channel padding.
    template<typename T>
    static __global__ void gemm_absmax_b_int8_kernel(GemmOperand<T> B, float* maxima, int count, int width, int stride)
    {
        const int tid = threadIdx.x;
        float peak = 0.f;
        for (unsigned int i = blockIdx.x * blockDim.x + tid; i < count; i += gridDim.x * blockDim.x)
        {
            const unsigned int index = width == stride ? i : i + (i / width) * (stride - width);
            peak = fmaxf(peak, fabsf(B[index]));
        }
        __shared__ float partial[8];
        peak = gemm_warp_max(peak);
        if (!(tid & 31))
            partial[tid / 32] = peak;
        __syncthreads();
        if (tid < 32)
        {
            peak = gemm_warp_max(tid < 8 ? partial[tid] : 0.f);
            if (tid == 0)
                maxima[blockIdx.x] = peak;
        }
    }

    // A model with constant A already has per-row scales. Combine them
    // with B here, independently of the layout of either operand.
    static __global__ void gemm_scales_int8_kernel(const float* maxima, int blocks, float* dynamic_scale,
                                                   float B_scale, const float* A_scales, float* descales, int M)
    {
        const int tid = threadIdx.x;
        if (blocks)
        {
            __shared__ float partial[8];
            float peak = gemm_warp_max(tid < blocks ? maxima[tid] : 0.f);
            if (!(tid & 31))
                partial[tid / 32] = peak;
            __syncthreads();
            peak = gemm_warp_max((tid & 31) < 8 ? partial[tid & 31] : 0.f);
            B_scale = peak == 0.f ? 1.f : 127.f / peak;
            if (!blockIdx.x && !tid)
                *dynamic_scale = B_scale;
        }
        const int row = blockIdx.x * blockDim.x + tid;
        if (A_scales && row < M)
            descales[row] = 1.f / (A_scales[row] * B_scale);
    }

    static __device__ __forceinline__ signed char gemm_quantize_int8_value(float value, float scale)
    {
        return (signed char)fminf(127.f, fmaxf(-127.f, roundf(value * scale)));
    }

    template<typename T>
    static __global__ void gemm_pack_b_int8_kernel(GemmOperand<T> B, signed char* packed, const float* scale, int count, int K, int stride)
    {
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count)
        {
            const unsigned int index = stride == K ? i : i + (i / K) * (stride - K);
            packed[i] = gemm_quantize_int8_value(B[index], *scale);
        }
    }

    // For row-major K by N inputs, fuse quantization and transpose.
    // Warps read consecutive columns and write consecutive K values.
    template<typename T>
    static __global__ void gemm_transpose_b_int8_kernel(GemmOperand<T> B, signed char* packed, const float* scale,
                                                        int N, int K, int stride, int tiles_n)
    {
        __shared__ signed char tile[32][33];
        const int x = threadIdx.x;
        const int y = threadIdx.y;
        const int j = blockIdx.x % tiles_n * 32;
        const int k = blockIdx.x / tiles_n * 32;
        #pragma unroll
        for (int r = 0; r < 32; r += 8)
        {
            if (k + y + r < K && j + x < N)
                tile[y + r][x] = gemm_quantize_int8_value(B[(k + y + r) * stride + j + x], *scale);
        }
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < 32; r += 8)
        {
            if (j + y + r < N && k + x < K)
                packed[(j + y + r) * K + k + x] = tile[x][y + r];
        }
    }

    // One contiguous group of up to 4 activations per thread per pass.
    // Reuse the loaded values for the max reduction and quantization.
    template<typename T, int Passes>
    static __global__ void gemm_pack_row_kernel(const ushort4* A, char4* packed, float* descales,
                                               int width, float B_scale)
    {
        const int tid = threadIdx.x;
        const size_t base = (size_t)blockIdx.x * width + tid;
        ushort4 v[Passes] = {};
        // FP16 and BF16 magnitudes have the same ordering as their unsigned
        // encodings. Convert only the winning value for the FP32 scale.
        unsigned magnitude = 0;
        #pragma unroll
        for (int p = 0; p < Passes; p++)
        {
            if (tid + p * blockDim.x < width)
                v[p] = A[base + p * blockDim.x];
            const unsigned a = max(v[p].x & 0x7fffu, v[p].y & 0x7fffu);
            const unsigned b = max(v[p].z & 0x7fffu, v[p].w & 0x7fffu);
            magnitude = max(magnitude, max(a, b));
        }
        __shared__ unsigned maxima[16];
#if __CUDA_ARCH__ >= 800
        magnitude = __reduce_max_sync(0xffffffffu, magnitude);
#else
        for (int offset = 16; offset; offset >>= 1)
            magnitude = max(magnitude, __shfl_xor_sync(0xffffffffu, magnitude, offset));
#endif
        if (!(tid & 31))
            maxima[tid / 32] = magnitude;
        __syncthreads();
        magnitude = (tid & 31) < blockDim.x / 32 ? maxima[tid & 31] : 0u;
#if __CUDA_ARCH__ >= 800
        magnitude = __reduce_max_sync(0xffffffffu, magnitude);
#else
        for (int offset = 16; offset; offset >>= 1)
            magnitude = max(magnitude, __shfl_xor_sync(0xffffffffu, magnitude, offset));
#endif
        const float maximum = (float)T{(unsigned short)magnitude};
        const float scale = maximum == 0.f ? 1.f : 127.f / maximum;
        if (tid == 0)
            descales[blockIdx.x] = 1.f / (scale * B_scale);
        #pragma unroll
        for (int p = 0; p < Passes; p++)
        {
            if (tid + p * blockDim.x < width)
            {
                char4 q;
                q.x = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].x} * scale)));
                q.y = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].y} * scale)));
                q.z = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].z} * scale)));
                q.w = (signed char)fminf(127.f, fmaxf(-127.f, roundf((float)T{v[p].w} * scale)));
                packed[base + p * blockDim.x] = q;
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
                                                     int K, int row_step, int k_step, float B_scale, const float* dynamic_scale)
    {
        const float descale = gemm_quantize_int8_row(A, packed + (size_t)blockIdx.x * K, K, row_step, k_step,
                                                     dynamic_scale ? *dynamic_scale : B_scale);
        if (threadIdx.x == 0)
            descales[blockIdx.x] = descale;
    }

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
#if __CUDA_ARCH__ >= 800
        return __reduce_add_sync(0xffffffffu, sum);
#else
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        return sum;
#endif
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
        // A single row has no independent row accumulators. Interleave the
        // four DP4A chains in each vector and combine before the warp sum.
        int partial[3] = {};
        #pragma unroll 2
        for (int k = lane; k < vectors; k += 32)
        {
            const int4 w = b[k];
            #pragma unroll
            for (int r = 0; r < Rows; r++)
            {
                const int4 v = a[r * vectors + k];
                sums[r] = __dp4a(v.x, w.x, sums[r]);
                if (Rows == 1)
                {
                    partial[0] = __dp4a(v.y, w.y, partial[0]);
                    partial[1] = __dp4a(v.z, w.z, partial[1]);
                    partial[2] = __dp4a(v.w, w.w, partial[2]);
                }
                else
                {
                    sums[r] = __dp4a(v.y, w.y, sums[r]);
                    sums[r] = __dp4a(v.z, w.z, sums[r]);
                    sums[r] = __dp4a(v.w, w.w, sums[r]);
                }
            }
        }
        if (Rows == 1)
            sums[0] = (sums[0] + partial[0]) + (partial[1] + partial[2]);
#if __CUDA_ARCH__ >= 800
        #pragma unroll
        for (int r = 0; r < Rows; r++)
            sums[r] = __reduce_add_sync(0xffffffffu, sums[r]);
#else
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
        {
            #pragma unroll
            for (int r = 0; r < Rows; r++)
                sums[r] += __shfl_down_sync(0xffffffffu, sums[r], offset);
        }
#endif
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
    template<int Rows, typename T, int Splits = 1>
    static __global__ void gemm_int8_mma_kernel(const int4* A, const int4* B, const float* descales,
                                               GemmInt8Output<T> out, int N, int K)
    {
#if __CUDA_ARCH__ >= 800
        const int lane = threadIdx.x & 31;
        const int i = blockIdx.y * Rows;
        const int warp = threadIdx.x / 32;
        const int j = Splits == 1 ? (blockIdx.x * (blockDim.x / 32) + warp) * 16 : blockIdx.x * 16;
        if (j >= N)
            return;
        const int stride = K / 16;
        const int t = lane & 3;
        const int4* a = A + (size_t)(i + lane / 4) * stride + t;
        const int4* b = B + (size_t)(j + lane / 4) * stride + t;
        int sums[Rows / 8][4] = {};
        #pragma unroll 2
        for (int k = Splits == 1 ? 0 : warp * 4; k < stride; k += Splits * 4)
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
        // For long products with few output tiles, warps in one CTA each
        // cover disjoint groups of 64 K values. Dequantize the sum once.
        if (Splits > 1)
        {
            __shared__ int4 partial[Splits][Rows / 8][32];
            if (warp)
            {
                #pragma unroll
                for (int s = 0; s < Rows / 8; s++)
                    partial[warp][s][lane] = make_int4(sums[s][0], sums[s][1], sums[s][2], sums[s][3]);
            }
            __syncthreads();
            if (warp)
                return;
            #pragma unroll
            for (int w = 1; w < Splits; w++)
            {
                #pragma unroll
                for (int s = 0; s < Rows / 8; s++)
                {
                    const int4 p = partial[w][s][lane];
                    sums[s][0] += p.x;
                    sums[s][1] += p.y;
                    sums[s][2] += p.z;
                    sums[s][3] += p.w;
                }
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
    static int gemm_pack_int8_activations(cudaStream_t stream, GemmOperand<T> a, signed char* aq, float* scales,
                                          int M, int K, int a_stride, bool transA, float B_scale, const float* dynamic_scale)
    {
        const int threads_per_block = 256;
        if (!dynamic_scale && !transA && a.narrow && a_stride == K && K % 4 == 0 && K <= 6144 && (uintptr_t)a.data % 8 == 0)
        {
            if (K <= 1024)
                gemm_pack_row_kernel<T, 1><<<M, threads_per_block, 0, stream>>>(
                    static_cast<const ushort4*>(a.data), reinterpret_cast<char4*>(aq), scales, K / 4, B_scale);
            else if (K > 3072 && M <= 32)
                gemm_pack_row_kernel<T, 3><<<M, 512, 0, stream>>>(
                    static_cast<const ushort4*>(a.data), reinterpret_cast<char4*>(aq), scales, K / 4, B_scale);
            else
                gemm_pack_row_kernel<T, 6><<<M, threads_per_block, 0, stream>>>(
                    static_cast<const ushort4*>(a.data), reinterpret_cast<char4*>(aq), scales, K / 4, B_scale);
        }
        else
            gemm_quantize_int8_kernel<<<M, threads_per_block, 0, stream>>>(
                a, aq, scales, K, transA ? 1 : a_stride, transA ? a_stride : 1, B_scale, dynamic_scale);
        return gemm_cuda_check(cudaGetLastError(), "quantize INT8 activations");
    }

    template<typename T>
    static int gemm_launch_int8(CudaCompute& cmd, cudaStream_t stream, const CudaMat& A, const CudaMat& B, const CudaMat& C,
                                const CudaMat& A_scales, CudaMat& output,
                                int M, int N, int K, bool transA, bool transB, bool trans_output,
                                int broadcast, float alpha, float beta, float B_scale, const Option& opt)
    {
        const GemmOperand<T> a = {A.gpu_data, A.elemsize == 2u};
        const GemmOperand<T> c = {C.gpu_data, C.elemsize == 2u};
        const int a_stride = A.dims == 3 ? (int)A.cstep : A.w;
        const int out_stride = output.dims == 3 ? (int)output.cstep : output.w;
        const GemmInt8Output<T> out = {c, output.gpu_data, out_stride, broadcast, trans_output,
                                       output.elemsize == 2u, alpha, beta};
        const bool constant_a = A.elemsize == 1u;
        const bool dynamic_b = B.elemsize != 1u;
        if (constant_a && (transA || A_scales.empty() || A_scales.w != M || A_scales.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  INT8 A requires contiguous K rows and M scales");
            return -1;
        }
        const bool packed_b = transB || dynamic_b;
        const signed char* bq = static_cast<const signed char*>(B.gpu_data);
        const int threads_per_block = 256;
        const int count = M * N;
        const bool packed_dot = opt.use_int8_storage && opt.use_int8_arithmetic && packed_b && K % 4 == 0;
        if (!constant_a && !dynamic_b && K <= 256 && N <= 128 && (size_t)count * K < 512 * 1024)
        {
            // Keep all eight warps for the row absmax. Only vary how many
            // CTAs repeat that work to cover independent output columns.
            const int groups = M <= 16 && K <= 128 ? (N + 7) / 8 : 1;
            const dim3 blocks_per_grid(M, groups);
            gemm_small_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                a, bq, out, N, K, transA ? 1 : a_stride, transA ? a_stride : 1, B_scale, transB, packed_dot);
            return gemm_cuda_check(cudaGetLastError(), "launch fused INT8 product");
        }

        CudaAllocator* allocator = opt.workspace_cudaallocator;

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
        const bool vector_dot = packed_dot && (M <= 3 || M == 8) && N >= 256 && K >= 256
                                && K % 16 == 0 && (uintptr_t)bq % 16 == 0;
        const bool use_blas = !mma && !vector_dot && packed_dot && M >= 4 && N % 4 == 0
                              && (size_t)count * K >= 512 * 1024 && count <= 16 * 1024 * 1024;
        // All temporary arrays share the command allocator. Keep each packed
        // operand 16-byte aligned for the vector and tensor-core paths.
        const size_t a_words = constant_a ? 0 : ((size_t)M * K + 15) / 16 * 4;
        const size_t b_words = dynamic_b ? ((size_t)N * K + 15) / 16 * 4 : 0;
        const int partials = dynamic_b ? std::min(256, (N * K - 1) / 512 + 1) : 0;
        const size_t words = a_words + b_words + M + (use_blas ? count : 0) + (dynamic_b ? partials + 1 : 0);
        CudaMat workspace;
        if (words <= INT_MAX)
            workspace.create((int)words, (size_t)4u, allocator);
        if (workspace.empty())
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  INT8 activation workspace allocation failed");
            return -100;
        }
        float* base = static_cast<float*>(workspace.gpu_data);
        float* scales = base + a_words + b_words;
        const signed char* aq = constant_a ? static_cast<const signed char*>(A.gpu_data) : reinterpret_cast<signed char*>(base);
        float* maxima = scales + M + (use_blas ? count : 0);
        float* dynamic_scale = dynamic_b ? maxima + partials : nullptr;
        const GemmOperand<T> b = {B.gpu_data, B.elemsize == 2u};
        const int b_stride = B.dims == 3 ? (int)B.cstep : B.w;
        if (dynamic_b)
        {
            gemm_absmax_b_int8_kernel<<<partials, threads_per_block, 0, stream>>>(b, maxima, N * K, B.w, b_stride);
            if (gemm_cuda_check(cudaGetLastError(), "reduce dynamic INT8 B"))
                return -1;
        }
        if (dynamic_b || constant_a)
        {
            const int blocks_per_grid = constant_a ? (M - 1) / threads_per_block + 1 : 1;
            gemm_scales_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                maxima, partials, dynamic_scale, B_scale, static_cast<const float*>(A_scales.gpu_data), scales, M);
            if (gemm_cuda_check(cudaGetLastError(), "compute INT8 scales"))
                return -1;
        }
        if (dynamic_b)
        {
            signed char* packed = reinterpret_cast<signed char*>(base + a_words);
            if (transB)
            {
                const int blocks_per_grid = (N * K - 1) / threads_per_block + 1;
                gemm_pack_b_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(b, packed, dynamic_scale, N * K, K, b_stride);
            }
            else
            {
                const int tiles_n = (N - 1) / 32 + 1;
                const int blocks_per_grid = tiles_n * ((K - 1) / 32 + 1);
                gemm_transpose_b_int8_kernel<<<blocks_per_grid, dim3(32, 8), 0, stream>>>(b, packed, dynamic_scale, N, K, b_stride, tiles_n);
            }
            if (gemm_cuda_check(cudaGetLastError(), "quantize dynamic INT8 B"))
                return -1;
            bq = packed;
        }
        if (!constant_a && gemm_pack_int8_activations(stream, a, reinterpret_cast<signed char*>(base), scales,
                                                      M, K, a_stride, transA, B_scale, dynamic_scale))
            return -1;

        if (use_blas)
        {
            cublasHandle_t handle;
            if (gemm_cuda_handle(cmd, handle) != 0)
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
            gemm_dequantize_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(sums, scales, out, count, N);
            return gemm_cuda_check(cudaGetLastError(), "dequantize INT32 product");
        }

        const bool aligned = (uintptr_t)aq % 16 == 0;
        if (mma && aligned)
        {
            const int4* pa = reinterpret_cast<const int4*>(aq);
            const int4* pb = reinterpret_cast<const int4*>(bq);
            if (!wide_mma && K >= 2048)
            {
                const dim3 blocks_per_grid(N / 16, M / 8);
                gemm_int8_mma_kernel<8, T, 4><<<blocks_per_grid, 128, 0, stream>>>(pa, pb, scales, out, N, K);
            }
            else if (wide_mma)
            {
                const dim3 blocks_per_grid(N / 16, M / 32);
                // A wide tile reuses B across 32 rows but leaves few warps
                // in flight. Share long K reductions across four warps.
                if (K >= 2048)
                    gemm_int8_mma_kernel<32, T, 4><<<blocks_per_grid, 128, 0, stream>>>(pa, pb, scales, out, N, K);
                else
                    gemm_int8_mma_kernel<32><<<blocks_per_grid, 32, 0, stream>>>(pa, pb, scales, out, N, K);
            }
            else
            {
                const dim3 blocks_per_grid((N - 1) / 32 + 1, M / 8);
                gemm_int8_mma_kernel<8><<<blocks_per_grid, 64, 0, stream>>>(pa, pb, scales, out, N, K);
            }
            return gemm_cuda_check(cudaGetLastError(), "launch INT8 tensor product");
        }

        if (vector_dot && aligned)
        {
            const int blocks_per_grid = (N - 1) / (threads_per_block / 32) + 1;
            auto kernel = M == 1 ? gemm_vector_int8_kernel<1, T>
                          : M == 2 ? gemm_vector_int8_kernel<2, T>
                          : M == 3 ? gemm_vector_int8_kernel<3, T> : gemm_vector_int8_kernel<8, T>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(aq, bq, scales, out, N, K);
            return gemm_cuda_check(cudaGetLastError(), "launch vectorized INT8 dot product");
        }

        const int blocks_per_grid = (count - 1) / (threads_per_block / 32) + 1;
        gemm_dot_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(aq, bq, scales, out, count, N, K, packed_b, packed_dot);
        return gemm_cuda_check(cudaGetLastError(), "launch INT8 dot product");
    }

    int gemm_cuda_int8(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                       int M, int N, int K, bool transA, bool transB, bool trans_output,
                       int broadcast_type_C, float alpha, float beta, float B_scale, CudaCompute& cmd, const Option& options)
    {
        return gemm_cuda_int8(A, B, C, CudaMat(), output, M, N, K, transA, transB, trans_output,
                              broadcast_type_C, alpha, beta, B_scale, cmd, options);
    }

    int gemm_cuda_int8(const CudaMat& A, const CudaMat& B, const CudaMat& C, const CudaMat& A_scales, CudaMat& output,
                       int M, int N, int K, bool transA, bool transB, bool trans_output,
                       int broadcast_type_C, float alpha, float beta, float B_scale, CudaCompute& cmd, const Option& options)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        Option opt = options;
        if (!opt.workspace_cudaallocator)
            opt.workspace_cudaallocator = cmd.blob_allocator();
        gemm_algorithm = "w8a8";
        if (opt.use_bf16_storage)
            return gemm_launch_int8<GemmStorage16<true>>(cmd, stream, A, B, C, A_scales, output, M, N, K, transA, transB, trans_output,
                                                         broadcast_type_C, alpha, beta, B_scale, opt);
        return gemm_launch_int8<GemmStorage16<false>>(cmd, stream, A, B, C, A_scales, output, M, N, K, transA, transB, trans_output,
                                                      broadcast_type_C, alpha, beta, B_scale, opt);
    }
#endif // NCNN_INT8

    // Block and per-channel weight quantization. W4A8 reuses the W4A16 weights.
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
            // NCNN's pack1 INT8 dot path combines the block and input
            // scales before multiplying A. Changing that FP32 rounding
            // point can change the integer code at half-integer ties.
            const int k = start + t;
            const float value = src.A[(size_t)i * src.row_step + (size_t)k * src.k_step];
            const float factor = src.scales ? __fmul_rn(scale, src.scales[k]) : scale;
            const float q = roundf(__fmul_rn(value, factor));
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
        bool w4_steps;

        __device__ __forceinline__ float divisor(size_t index) const
        {
            // Recover the original FP32 divisor before computing its reciprocal.
            if (w4_steps)
                return __frcp_rn(__half2float(__ushort_as_half(static_cast<const unsigned short*>(scales)[index])));
            return static_cast<const float*>(scales)[index];
        }

        __device__ __forceinline__ float scale(int j, int g) const
        {
            const size_t index = (size_t)j * groups + g;
            if (term == 900)
                return __half2float(__ushort_as_half(static_cast<const unsigned short*>(scales)[index]));
            return divisor(index);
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
                                                     GemmInt8Output<T> out, int count, int N, int vectors, int first_row)
    {
        const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (index >= count)
            return;
        const int i = first_row + index / N * Rows;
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
                                                    int count, int N, int K, int first_row)
    {
        const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (index >= count)
            return;
        const int i = first_row + index / N * Rows;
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

    // Each lane handles sixteen contiguous weights. A dense group spans
    // two lanes. Compact groups omit the known zero tail. A keeps its full K.
    template<bool Compact, int Rows, typename Input, typename T, bool Shared = false>
    static __global__ void gemm_w6_vector_kernel(const Input* A, int stride, GemmPackedWeights B, GemmInt8Output<T> out,
                                                 int M, int N, int count)
    {
        const int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (index >= count)
            return;

        const int i = Rows == 1 ? 0 : index / N * Rows;
        const int j = Rows == 1 ? index : index % N;
        const int lane = threadIdx.x & 31;
        const unsigned char* row = B.data + (size_t)j * B.row_bytes;
        const int segments = B.groups * (Compact ? 1 : 2);
        float sums[Rows] = {};
        for (int p = lane; p < segments; p += 32)
        {
            unsigned int x, y, z;
            float divisor;
            if (Shared)
            {
                // Restore the same FP32 divisor as in the compact records.
                const int index = j * B.groups + p;
                const int total = N * B.groups;
                const uint2 pair = __ldcs(reinterpret_cast<const uint2*>(B.data) + index);
                x = pair.x;
                y = pair.y;
                z = __ldcs(reinterpret_cast<const unsigned int*>(B.data + 8 * total) + index);
                const int code = reinterpret_cast<const signed char*>(B.data + 12 * total)[index];
                const unsigned short step = reinterpret_cast<const unsigned short*>(B.data + 13 * total)[index / 16];
                divisor = code ? __frcp_rn(__half2float(__ushort_as_half(step)) * code) : 1.f;
            }
            else if (Compact)
            {
                const uint4 v = reinterpret_cast<const uint4*>(row)[p];
                x = v.x;
                y = v.y;
                z = v.z;
                divisor = __uint_as_float(v.w);
            }
            else
            {
                const uint3 v = reinterpret_cast<const uint3*>(row)[p];
                x = v.x;
                y = v.y;
                z = v.z;
                divisor = static_cast<const float*>(B.scales)[(size_t)j * B.groups + p / 2];
            }
            const float scale = __frcp_rn(divisor);
            // Four consecutive little-endian 24-bit chunks, each carrying
            // four 6-bit codes. Flipping bit 5 biases [-32, 31] by 32.
            const unsigned int words[4] = {x, (x >> 24) | (y << 8), (y >> 16) | (z << 16), z >> 8};
            float weights[16];
            #pragma unroll
            for (int t = 0; t < 16; t++)
            {
                const unsigned int code = (words[t / 4] >> (6 * (t & 3))) & 63u;
                weights[t] = (__uint_as_float(code ^ 0x4b000020u) - 8388640.f) * scale;
            }
            #pragma unroll
            for (int r = 0; r < Rows; r++)
            {
                if (Rows > 1 && i + r >= M)
                    continue;
                const Input* a = A + (size_t)(i + r) * stride + p * (Compact ? 32 : 16);
                float dot[4] = {};
                #pragma unroll
                for (int k = 0; k < 16; k += 8)
                {
                    GemmVector8<Input> v;
                    // An external view can start at an offset, even on the first row.
                    if ((uintptr_t)a % alignof(GemmVector8<Input>) == 0)
                        v = *reinterpret_cast<const GemmVector8<Input>*>(a + k);
                    else
                    {
                        #pragma unroll
                        for (int t = 0; t < 8; t++)
                            v.values[t] = a[k + t];
                    }
                    #pragma unroll
                    for (int t = 0; t < 8; t++)
                        dot[t & 3] += (float)v.values[t] * weights[k + t];
                }
                sums[r] += (dot[0] + dot[1]) + (dot[2] + dot[3]);
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; r++)
        {
            for (int delta = 16; delta; delta /= 2)
                sums[r] += __shfl_down_sync(0xffffffffu, sums[r], delta);
            if (lane == 0 && (Rows == 1 || i + r < M))
                out.store_value(sums[r], i + r, j, N);
        }
    }

    template<typename Input, typename T>
    static int gemm_launch_w6_vector(cudaStream_t stream, const Input* A, int stride, GemmPackedWeights B, GemmInt8Output<T> out,
                                     int M, int N, bool compact)
    {
        const int count = (M / 2 + M % 2) * N;
        const bool shared = compact && B.groups % 16 == 0 && B.row_bytes == B.groups / 16 * 210;
        const int threads_per_block = shared ? 256 : 128;
        const int blocks_per_grid = (count - 1) / (threads_per_block / 32) + 1;
        auto kernel = shared ? (M == 1 ? gemm_w6_vector_kernel<true, 1, Input, T, true> : gemm_w6_vector_kernel<true, 2, Input, T, true>)
                    : compact ? (M == 1 ? gemm_w6_vector_kernel<true, 1, Input, T> : gemm_w6_vector_kernel<true, 2, Input, T>)
                              : (M == 1 ? gemm_w6_vector_kernel<false, 1, Input, T> : gemm_w6_vector_kernel<false, 2, Input, T>);
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(A, stride, B, out, M, N, count);
        return gemm_cuda_check(cudaGetLastError(), "launch vectorized W6 product");
    }

    // Flip the sign bit to bias a two's-complement nibble by 8. The FP32
    // spacing at 2^23 is one, so subtracting 2^23 + 8 recovers q exactly.
    static __device__ __forceinline__ float gemm_w4_code(unsigned int word, int k)
    {
        return __uint_as_float(((word >> (4 * k)) & 15u) ^ 0x4b000008u) - 8388616.f;
    }

    // The two reciprocal inputs are normal FP32 values for every finite, nonzero half step.
    // SM89 uses one residual correction for this restricted domain.
    static __device__ __forceinline__ float gemm_w4_step_rcp(float x)
    {
#if __CUDA_ARCH__ == 890
        float y;
        asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
        return __fmaf_rn(y, __fmaf_rn(-x, y, 1.f), y);
#else
        return __frcp_rn(x);
#endif
    }

    // Four adjacent lanes load a full 32-weight group. Each lane consumes
    // eight consecutive activations and one word of the original NCNN B.
    template<typename Input, typename T, int Steps = 0>
    static __global__ void gemm_w4_vector_kernel(const void* A, int stride, GemmPackedWeights B, GemmInt8Output<T> out, int N)
    {
        constexpr bool Compact = Steps > 0;
        const int i = Compact ? 0 : blockIdx.y;
        const int j = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (j >= N)
            return;

        const unsigned int lane = threadIdx.x & 31;
        // The packed matrix fits in INT_MAX bytes and each group holds four words.
        const unsigned int base = (unsigned int)j * B.groups;
        const unsigned int* row = reinterpret_cast<const unsigned int*>(B.data) + base * 4;
        const GemmVector8<Input>* values = static_cast<const GemmVector8<Input>*>(A) + (size_t)i * stride;
        float sum = 0.f;
        // Only unroll complete sets of 256 activations for a single BF16 row.
        // All other cases retain the per-lane bounds check.
        constexpr int unroll_count = Compact ? Steps : 1;
        for (unsigned int q = lane; q < (unsigned int)B.groups * 4; q += 32 * unroll_count)
        {
            #pragma unroll
            for (int u = 0; u < unroll_count; ++u)
            {
                const unsigned int p = q + u * 32;
                const unsigned int word = row[p];
                const unsigned int index = base + p / 4;
                const float scale = Compact ? gemm_w4_step_rcp(gemm_w4_step_rcp(__half2float(__ushort_as_half(static_cast<const unsigned short*>(B.scales)[index]))))
                                            : __frcp_rn(B.divisor(index));
                const GemmVector8<Input> a = values[p];
                float dot[2] = {};
                #pragma unroll
                for (int t = 0; t < 8; t++)
                    dot[t & 1] += (float)a.values[t] * gemm_w4_code(word, t);
                sum += (dot[0] + dot[1]) * scale;
            }
        }
        for (int delta = 16; delta; delta /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, delta);
        if (lane == 0)
            out.store_value(sum, i, j, N);
    }

    // Permute each activation vector once without changing any BF16 bits.
    static __global__ void gemm_w4_prepare_a_kernel(const uint4* input, uint4* output, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const uint4 v = input[i];
        output[i] = make_uint4(__byte_perm(v.x, v.z, 0x5410), __byte_perm(v.x, v.z, 0x7632),
                               __byte_perm(v.y, v.w, 0x5410), __byte_perm(v.y, v.w, 0x7632));
    }

    // Transpose the FP32 multipliers so adjacent lanes read adjacent columns.
    static __global__ void gemm_w4_prepare_scales_kernel(GemmPackedWeights B, float* output, int N)
    {
        __shared__ float tile[32][33];
        const int x = threadIdx.x;
        const int y = threadIdx.y;
        const int group = blockIdx.x * 32;
        const int col = blockIdx.y * 32;
        #pragma unroll
        for (int i = 0; i < 32; i += 8)
        {
            if (group + x < B.groups)
                tile[y + i][x] = __frcp_rn(B.divisor((size_t)(col + y + i) * B.groups + group + x));
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 32; i += 8)
        {
            if (group + y + i < B.groups)
                output[(size_t)(group + y + i) * N + col + x] = tile[x][y + i];
        }
    }

    // A warp owns Rows x Cols. Each lane loads eight adjacent BF16 values.
    // Match the K order of B's nibble pairs (0,4), (1,5), (2,6), (3,7).
    template<int Rows, int Cols, typename T, bool Full = false, bool Prepared = false>
    static __global__ void gemm_w4_bf16_mma_kernel(const uint4* A, int stride, GemmPackedWeights B, GemmInt8Output<T> out, int M, int N)
    {
#if __CUDA_ARCH__ >= 800
        const int lane = threadIdx.x & 31;
        const int t = lane & 3;
        const int row = (Full ? blockIdx.x : blockIdx.y) * Rows + lane / 4;
        const int col = ((Full ? blockIdx.y : blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * Cols;
        if (!Full && col >= N)
            return;

        const unsigned int* codes = reinterpret_cast<const unsigned int*>(B.data);
        float sums[Rows / 16][Cols / 8][4] = {};
        float inverse[Cols / 8];
        // Traverse M first for complete tiles and limit unrolling for larger tiles.
        constexpr int step = Prepared ? (Rows == 64 ? 1 : 2) : Full ? 4 : 1;
        for (int start = 0; start < B.groups; start += step)
        {
            #pragma unroll
            for (int offset = 0; offset < step; offset++)
            {
                const int g = start + offset;
                unsigned int a[Rows / 8][4];
                #pragma unroll
                for (int r = 0; r < Rows / 8; r++)
                {
                    const int i = Full ? row + 8 * r : min(row + 8 * r, M - 1);
                    const uint4 v = A[(size_t)i * stride + g * 4 + t];
                    a[r][0] = Prepared ? v.x : __byte_perm(v.x, v.z, 0x5410);
                    a[r][1] = Prepared ? v.y : __byte_perm(v.x, v.z, 0x7632);
                    a[r][2] = Prepared ? v.z : __byte_perm(v.y, v.w, 0x5410);
                    a[r][3] = Prepared ? v.w : __byte_perm(v.y, v.w, 0x7632);
                }

                #pragma unroll
                for (int c = 0; c < Cols / 8; c++)
                {
                    const int j = Full ? col + c * 8 + lane / 4 : min(col + c * 8 + lane / 4, N - 1);
                    const size_t base = (size_t)j * B.groups + g;
                    const unsigned int word = codes[base * 4 + t];
                    float s0, s1;
                    if (Prepared)
                    {
                        const float2 pair = ((const float2*)B.scales)[((size_t)g * N + col + c * 8) / 2 + t];
                        s0 = pair.x;
                        s1 = pair.y;
                    }
                    else
                    {
                        if ((g & 3) == 0)
                            inverse[c] = __frcp_rn(B.divisor(base + (Full ? t : min(t, B.groups - 1 - g))));
                        s0 = __shfl_sync(0xffffffffu, inverse[c], 8 * t + (g & 3));
                        s1 = __shfl_sync(0xffffffffu, inverse[c], 8 * t + 4 + (g & 3));
                    }

                    // BF16 has unit spacing at 128. Unbias both codes with a
                    // single packed FMA, without rounding the FP32 block scale.
                    unsigned int b[4];
                    #pragma unroll
                    for (int k = 0; k < 4; k++)
                    {
                        const unsigned int pair = ((word >> (4 * k)) & 0x000f000fu) ^ 0x43084308u;
                        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(b[k]) : "r"(pair), "r"(0x3f803f80u), "r"(0xc308c308u));
                    }

                    #pragma unroll
                    for (int r = 0; r < Rows / 16; r++)
                    {
                        float d[4] = {};
                        #pragma unroll
                        for (int k = 0; k < 4; k += 2)
                        {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                         : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                                         : "r"(a[2 * r][k]), "r"(a[2 * r + 1][k]), "r"(a[2 * r][k + 1]), "r"(a[2 * r + 1][k + 1]),
                                           "r"(b[k]), "r"(b[k + 1]));
                        }
                        #pragma unroll
                        for (int p = 0; p < 4; p++)
                            sums[r][c][p] += d[p] * (p & 1 ? s1 : s0);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < Rows / 16; r++)
        {
            #pragma unroll
            for (int c = 0; c < Cols / 8; c++)
            {
                #pragma unroll
                for (int p = 0; p < 4; p++)
                {
                    const int i = row + r * 16 + p / 2 * 8;
                    const int j = col + c * 8 + t * 2 + (p & 1);
                    if (Full || (i < M && j < N))
                        out.store_value(sums[r][c][p], i, j, N);
                }
            }
        }
#endif
    }

    // Stage K in a permuted order for bank-friendly transposed writes
    // and vector reads. Smaller grids use 2 x 4 instead of 4 x 4 fragments
    // to expose more parallelism without changing FP32 accumulation order.
    template<int Tile, typename T>
    static __global__ void gemm_w4_fp32_tile_kernel(const float4* A, int stride, GemmPackedWeights B, GemmInt8Output<T> out, int M, int N)
    {
        __shared__ __align__(16) float left[32][Tile + 4];
        __shared__ __align__(16) float right[32][Tile + 8];
        const int row = blockIdx.y * Tile;
        const int col = blockIdx.x * Tile;
        const int tid = threadIdx.x;
        const int rows = Tile / 16;
        const int i = tid / 8 % 16 * rows;
        const int j = (tid % 8 + tid / 128 * 8) * 4;
        const int r0 = tid / 8;
        const int r1 = r0 + Tile / 2;
        const float4* a0 = A + (size_t)min(row + r0, M - 1) * stride + tid % 8;
        const float4* a1 = A + (size_t)min(row + r1, M - 1) * stride + tid % 8;
        const size_t base = (size_t)min(col + tid / 4, N - 1) * B.groups;
        const unsigned int* codes = reinterpret_cast<const unsigned int*>(B.data) + base * 4 + tid % 4;

        float4 v0 = a0[0];
        float4 v1 = a1[0];
        unsigned int word = codes[0];
        float divisor = B.divisor(base);
        float sums[rows][4] = {};
        for (int g = 0; g < B.groups; g++)
        {
            left[tid % 8][r0] = v0.x;
            left[tid % 8 + 8][r0] = v0.y;
            left[tid % 8 + 16][r0] = v0.z;
            left[tid % 8 + 24][r0] = v0.w;
            left[tid % 8][r1] = v1.x;
            left[tid % 8 + 8][r1] = v1.y;
            left[tid % 8 + 16][r1] = v1.z;
            left[tid % 8 + 24][r1] = v1.w;
            const float scale = __frcp_rn(divisor);
            #pragma unroll
            for (int k = 0; k < 8; k++)
                right[tid % 4 + k * 4][tid / 4] = gemm_w4_code(word, k) * scale;
            __syncthreads();

            if (g + 1 < B.groups)
            {
                v0 = a0[(g + 1) * 8];
                v1 = a1[(g + 1) * 8];
                word = codes[(g + 1) * 4];
                divisor = B.divisor(base + g + 1);
            }

            #pragma unroll
            for (int k = 0; k < 32; k++)
            {
                const float* ap = &left[k % 4 * 8 + k / 4][i];
                float4 a;
                if (rows == 2)
                {
                    const float2 pair = *reinterpret_cast<const float2*>(ap);
                    a = make_float4(pair.x, pair.y, 0.f, 0.f);
                }
                else
                    a = *reinterpret_cast<const float4*>(ap);
                const float4 b = *reinterpret_cast<const float4*>(&right[k % 8 * 4 + k / 8][j]);
                const float av[4] = {a.x, a.y, a.z, a.w};
                const float bv[4] = {b.x, b.y, b.z, b.w};
                #pragma unroll
                for (int r = 0; r < rows; r++)
                {
                    #pragma unroll
                    for (int c = 0; c < 4; c++)
                        sums[r][c] += av[r] * bv[c];
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < rows; r++)
        {
            #pragma unroll
            for (int c = 0; c < 4; c++)
            {
                if (row + i + r < M && col + j + c < N)
                    out.store_value(sums[r][c], row + i + r, col + j + c, N);
            }
        }
    }

    // Decode a 32-wide slice of W4/W6 once for 32 rows. Each thread
    // accumulates a 4 x 2 register tile. A slice never crosses a scale group.
    template<int Bits, typename T>
    static __global__ void gemm_weight_tile_kernel(GemmWeightInput<T> A, GemmPackedWeights B, GemmInt8Output<T> out,
                                                   int M, int N, int K)
    {
        __shared__ float tile_a[32][33];
        __shared__ float tile_b[32][33];
        const int row = blockIdx.y * 32;
        const int col = blockIdx.x * 32;
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x / 32;
        const int i = threadIdx.x / 16;
        const int j = threadIdx.x % 16;
        float sums[4][2] = {};
        for (int g = 0; g < B.groups; g++)
        {
            // Each lane supplies one column scale for the entire group.
            const float inverse = col + lane < N ? __fdiv_rn(1.f, B.scale(col + lane, g)) : 0.f;
            const int start = g * B.block_size;
            const int end = start + min(B.block_size, K - start);
            for (int k = start; k < end; k += 32)
            {
                #pragma unroll
                for (int p = warp; p < 32; p += 4)
                {
                    tile_a[lane][p] = row + p < M ? A.load(row + p, k + lane) : 0.f;
                    float b = 0.f;
                    if (col + p < N)
                    {
                        const unsigned char* data = B.data + (size_t)(col + p) * B.row_bytes;
                        const float factor = __shfl_sync(0xffffffffu, inverse, p);
                        b = gemm_unpack_weight<Bits>(data, k + lane) * factor;
                    }
                    tile_b[lane][p] = b;
                }
                __syncthreads();

                #pragma unroll
                for (int t = 0; t < 32; t++)
                {
                    #pragma unroll
                    for (int r = 0; r < 4; r++)
                    {
                        #pragma unroll
                        for (int c = 0; c < 2; c++)
                            sums[r][c] += tile_a[t][i + r * 8] * tile_b[t][j + c * 16];
                    }
                }
                __syncthreads();
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; r++)
        {
            #pragma unroll
            for (int c = 0; c < 2; c++)
            {
                if (row + i + r * 8 < M && col + j + c * 16 < N)
                    out.store_value(sums[r][c], row + i + r * 8, col + j + c * 16, N);
            }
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
    template<int Bits, typename T>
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
                    const unsigned char* b = B.data + (size_t)(col + j * 8 + lane / 4) * B.row_bytes;
                    int b0;
                    int b1;
                    if (Bits == 4)
                    {
                        const unsigned short* p = reinterpret_cast<const unsigned short*>(b) + k / 4 + t;
                        b0 = gemm_unpack_four_int4(p[0]);
                        b1 = gemm_unpack_four_int4(p[4]);
                    }
                    else
                    {
                        const int* p = reinterpret_cast<const int*>(b) + k / 4 + t;
                        b0 = p[0];
                        b1 = p[4];
                    }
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
                scales[j] = B.scale(col + j / 2 * 8 + t * 2 + j % 2, g);
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const float descale = descales[(size_t)rows[i] * B.groups + g];
                #pragma unroll
                for (int j = 0; j < 4; j++)
                {
                    const int dot = dots[i / 2][j / 2][i % 2 * 2 + j % 2];
                    const float product = dot * descale;
                    sums[i][j] += Bits == 4 || B.term < 900 ? __fdiv_rn(product, scales[j]) : product * scales[j];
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

    template<int Rows, typename T>
    static int gemm_launch_weight_dot(cudaStream_t stream, GemmWeightInput<T> src, GemmPackedWeights weights, GemmInt8Output<T> out,
                                      const signed char* aq, const float* factors, int M, int N, int K, int bits,
                                      int threads_per_block, int first_row = 0)
    {
        const int count = M / Rows * N;
        const int blocks_per_grid = (count - 1) / (threads_per_block / 32) + 1;
        if (aq)
        {
            if (bits == 4)
                gemm_weight_int8_kernel<4, Rows><<<blocks_per_grid, threads_per_block, 0, stream>>>(aq, factors, weights, out, count, N, K, first_row);
            else
                gemm_weight_int8_kernel<8, Rows><<<blocks_per_grid, threads_per_block, 0, stream>>>(aq, factors, weights, out, count, N, K, first_row);
        }
        else if (weights.term >= 901 && src.A.narrow && src.k_step == 1 && K % 4 == 0 && src.row_step % 4 == 0
                 && (uintptr_t)src.A.data % 8 == 0)
        {
            gemm_channel_float_kernel<Rows><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const ushort4*>(src.A.data), src.row_step / 4, reinterpret_cast<const char4*>(weights.data),
                static_cast<const float*>(weights.scales), out, count, N, K / 4, first_row);
        }
        else if (bits == 4)
            gemm_weight_float_kernel<4, Rows><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, weights, out, count, N, K, first_row);
        else if (bits == 6)
            gemm_weight_float_kernel<6, Rows><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, weights, out, count, N, K, first_row);
        else
            gemm_weight_float_kernel<8, Rows><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, weights, out, count, N, K, first_row);
        return gemm_cuda_check(cudaGetLastError(), aq ? "launch packed integer product" : "launch packed floating-point product");
    }

    template<typename T>
    static int gemm_launch_weight_quantized(cudaStream_t stream, const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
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
                                           groups, quant.block_size, term, term == 400 && scales.elemsize == 2u};
        const bool quantize_A = (quant.bits == 8 && term < 900)
                                || (opt.use_int8_inference && (term == 900 || term == 902 || quant.w4a8));
        // Only standard, complete 32-wide W6 groups have this layout.
        // Compact weights use the same decoder for every activation shape.
        const bool compact_w6 = term == 600 && scales.empty();
        if (compact_w6 && (transA || K % 32 || (B.w != groups * 16 && (groups % 16 || B.w != groups / 16 * 210))))
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  invalid compact W6 layout");
            return -1;
        }
        if (term == 600 && !transA && K % 32 == 0 && (compact_w6 || M < 16))
        {
            gemm_algorithm = !compact_w6 ? "w6_vector"
                           : B.w == groups * 16 ? "w6_vector_zero_tail" : "w6_vector_shared";
            if (src.A.narrow)
                return gemm_launch_w6_vector(stream, static_cast<const T*>(A.gpu_data), a_stride, weights, out, M, N, compact_w6);
            return gemm_launch_w6_vector(stream, static_cast<const float*>(A.gpu_data), a_stride, weights, out, M, N, compact_w6);
        }

        // NCNN 400 stores one signed FP32 divisor per 32 adjacent K codes.
        // Other formats, partial groups and transposed A keep the general path.
        // A may be a view. Both its first vector and its row step must be aligned.
        if (term == 400 && !quantize_A && !transA && K % 32 == 0 && a_stride % 8 == 0
            && (uintptr_t)A.gpu_data % alignof(uint4) == 0
            && (A.elemsize == 4u || opt.use_bf16_storage) && M <= 65535 * 16)
        {
            if (M < 16)
            {
                gemm_algorithm = "w4_vector";
                const bool compact = M == 1 && src.A.narrow && weights.w4_steps;
                // Use fewer unrolled loads on long rows to limit register pressure.
                const bool long_row = compact && K >= 8192 && K % 512 == 0;
                const bool few_columns = compact && !long_row && N <= 4096 && K % 1280 == 0;
                const int threads_per_block = long_row ? 256 : few_columns ? 64 : 128;
                const int warps = threads_per_block / 32;
                const dim3 blocks_per_grid((N - 1) / warps + 1, M);
                const auto kernel = !src.A.narrow ? gemm_w4_vector_kernel<float, T>
                    : long_row ? gemm_w4_vector_kernel<GemmStorage16<true>, T, 2>
                    : few_columns ? gemm_w4_vector_kernel<GemmStorage16<true>, T, 5>
                    : compact && K % 768 == 0 ? gemm_w4_vector_kernel<GemmStorage16<true>, T, 3>
                    : compact && K % 512 == 0 ? gemm_w4_vector_kernel<GemmStorage16<true>, T, 2>
                                              : gemm_w4_vector_kernel<GemmStorage16<true>, T>;
                kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(A.gpu_data, a_stride / 8, weights, out, N);
                return gemm_cuda_check(cudaGetLastError(), "launch vectorized W4 product");
            }
            if (src.A.narrow)
            {
                const size_t elements = (size_t)M * N;
                const bool small = M < 32 || elements < 512 * 1024;
                // Short products read A and B directly. Prepare vectors and multipliers
                // only when enough rows reuse each weight group.
                const bool full = M >= 64 && M % 32 == 0 && N >= 512 && N % 64 == 0 && N / 32 <= 65535 && K % 128 == 0;
                const bool prepared = full && M >= 256 && elements >= 1024 * 1024 && a_stride == K && (size_t)M * K <= INT_MAX;
                const bool narrow = full && elements < 1024 * 1024;
                // Wider projections reuse decoded weights across more rows.
                const bool tall = prepared && M % 64 == 0 && N % 128 == 0 && (size_t)K * N >= 16u * 1024 * 1024;
                const auto kernel = tall ? gemm_w4_bf16_mma_kernel<64, 32, T, true, true>
                                  : prepared ? gemm_w4_bf16_mma_kernel<32, 16, T, true, true>
                                  : narrow ? gemm_w4_bf16_mma_kernel<16, 32, T, true>
                                  : full ? gemm_w4_bf16_mma_kernel<32, 32, T, true>
                                  : small ? gemm_w4_bf16_mma_kernel<16, 16, T> : gemm_w4_bf16_mma_kernel<32, 32, T>;
                bool supported;
                if (gemm_mma_available(kernel, supported))
                    return -1;
                if (supported)
                {
                    gemm_algorithm = "w4_bf16_mma";
                    const int rows = full ? (tall ? 64 : narrow ? 16 : 32) : small ? 16 : 32;
                    const int cols = full ? (prepared && !tall ? 16 : 32) : rows;
                    const int threads_per_block = prepared ? 128 : full ? (narrow ? 32 : 64) : elements < 1024 * 1024 ? 32 : 128;
                    const int warps = threads_per_block / 32;
                    const dim3 blocks_per_grid = full ? dim3(M / rows, N / (cols * warps))
                                                      : dim3((N - 1) / (cols * warps) + 1, (M - 1) / rows + 1);
                    CudaMat packed_a;
                    CudaMat multipliers;
                    const uint4* left = static_cast<const uint4*>(A.gpu_data);
                    GemmPackedWeights right = weights;
                    if (prepared)
                    {
                        packed_a.create(K, M, (size_t)2u, opt.workspace_cudaallocator);
                        multipliers.create(N, groups, (size_t)4u, opt.workspace_cudaallocator);
                        if (packed_a.empty() || multipliers.empty())
                        {
                            NCNN_LOGE("  *  CUDA Gemm forward failed  W4 tensor workspace allocation failed");
                            return -100;
                        }
                        const int count = M * K / 8;
                        gemm_w4_prepare_a_kernel<<<(count - 1) / 256 + 1, 256, 0, stream>>>(left, (uint4*)packed_a.gpu_data, count);
                        if (gemm_cuda_check(cudaGetLastError(), "prepare W4 activations"))
                            return -1;
                        gemm_w4_prepare_scales_kernel<<<dim3((groups - 1) / 32 + 1, N / 32), dim3(32, 8), 0, stream>>>(
                            weights, (float*)multipliers.gpu_data, N);
                        if (gemm_cuda_check(cudaGetLastError(), "prepare W4 multipliers"))
                            return -1;
                        left = (const uint4*)packed_a.gpu_data;
                        right.scales = multipliers.gpu_data;
                    }
                    kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(left, a_stride / 8, right, out, M, N);
                    return gemm_cuda_check(cudaGetLastError(), "launch W4 BF16 tensor product");
                }
            }
            else if (M >= 32 && N >= 64)
            {
                gemm_algorithm = "w4_fp32_tile";
                const int tile = (size_t)M * N < 512 * 1024 ? 32 : 64;
                const int threads_per_block = tile * 4;
                const dim3 blocks_per_grid((N - 1) / tile + 1, (M - 1) / tile + 1);
                const auto kernel = tile == 32 ? gemm_w4_fp32_tile_kernel<32, T> : gemm_w4_fp32_tile_kernel<64, T>;
                kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    static_cast<const float4*>(A.gpu_data), a_stride / 4, weights, out, M, N);
                return gemm_cuda_check(cudaGetLastError(), "launch tiled W4 FP32 product");
            }
        }

        CudaAllocator* allocator = opt.workspace_cudaallocator;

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
                gemm_rotate_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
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
            gemm_quantize_blocks_kernel<<<M * groups, quant.block_size <= 128 ? 32 : 256, 0, stream>>>(
                src, aq, factors, K, groups, quant.block_size);
            if (gemm_cuda_check(cudaGetLastError(), "launch block activation quantization"))
                return -1;
        }

        // MMA reads complete K groups and 16 output columns per warp.
        // The last M tile predicates its stores, including non-multiple rows.
        auto mma_kernel = quant.bits == 4 ? gemm_weight_mma_kernel<4, T> : gemm_weight_mma_kernel<8, T>;
        bool tensor = false;
        if (aq && M >= 8 && N <= 65535 * 64 && N % 16 == 0 && quant.block_size % 32 == 0 && K % quant.block_size == 0
            && (size_t)M * N >= 8192 && (uintptr_t)weights.data % (quant.bits / 2) == 0 && (uintptr_t)aq % 4 == 0)
        {
            if (gemm_mma_available(mma_kernel, tensor))
                return -1;
        }

        // Small grids leave too few active warps to amortize shared staging.
        const bool shared_tile = !aq && quant.bits < 8 && src.k_step == 1 && M >= 32 && M <= 65535 * 32
                                 && N >= 32 && K >= 128 && K % 32 == 0 && (size_t)M * N >= 128 * 1024;
        if (shared_tile)
        {
            const dim3 blocks_per_grid((N - 1) / 32 + 1, (M - 1) / 32 + 1);
            auto kernel = quant.bits == 4 ? gemm_weight_tile_kernel<4, T> : gemm_weight_tile_kernel<6, T>;
            kernel<<<blocks_per_grid, 128, 0, stream>>>(src, weights, out, M, N, K);
            return gemm_cuda_check(cudaGetLastError(), "launch tiled packed floating-point product");
        }

        if (tensor)
        {
            const int threads = 128;
            const dim3 blocks_per_grid((M - 1) / 32 + 1, (N - 1) / (16 * (threads / 32)) + 1);
            mma_kernel<<<blocks_per_grid, threads, 0, stream>>>(
                reinterpret_cast<const int*>(aq), factors, weights, out, M, N, K);
            return gemm_cuda_check(cudaGetLastError(), "launch packed integer tensor product");
        }

        const int threads = 256;
        if (M >= 4 && (size_t)M * N >= 8192)
        {
            // Keep global row indices for scales, bias and transposed tail stores.
            const int rows = M / 4 * 4;
            const int ret = gemm_launch_weight_dot<4>(stream, src, weights, out, aq, factors, rows, N, K, quant.bits, threads);
            if (ret != 0 || rows == M)
                return ret;
            return gemm_launch_weight_dot<1>(stream, src, weights, out, aq, factors, M - rows, N, K, quant.bits, threads, rows);
        }
        return gemm_launch_weight_dot<1>(stream, src, weights, out, aq, factors, M, N, K, quant.bits, threads);
    }

    int gemm_cuda_weight_quantized(const CudaMat& A, const CudaMat& B, const CudaMat& C, CudaMat& output,
                                   const CudaMat& scales, const CudaMat& input_scales, const GemmWeightQuantization& quant,
                                   int M, int N, int K, bool transA, bool trans_output, int broadcast_type_C,
                                   float alpha, float beta, int quantize_term, CudaCompute& cmd, const Option& options)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Gemm forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        Option opt = options;
        if (!opt.workspace_cudaallocator)
            opt.workspace_cudaallocator = cmd.blob_allocator();
        gemm_algorithm = "weight_quantized";
        if (opt.use_bf16_storage)
            return gemm_launch_weight_quantized<GemmStorage16<true>>(stream, A, B, C, output, scales, input_scales, quant,
                                                                      M, N, K, transA, trans_output, broadcast_type_C, alpha, beta, quantize_term, opt);
        return gemm_launch_weight_quantized<GemmStorage16<false>>(stream, A, B, C, output, scales, input_scales, quant,
                                                                   M, N, K, transA, trans_output, broadcast_type_C, alpha, beta, quantize_term, opt);
    }
#endif // NCNN_WEIGHT_QUANT

} // namespace ncnn

#endif // NCNN_CUDA
