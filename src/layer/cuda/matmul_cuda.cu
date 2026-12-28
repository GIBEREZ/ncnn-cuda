// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "matmul_cuda.h"

#if NCNN_CUDA

#include "command.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
#include <type_traits>

namespace ncnn {

    struct MatMulBFloat16
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return __uint_as_float((unsigned int)bits << 16);
        }

        __device__ void operator=(float value)
        {
            // Match ncnn::float32_to_bfloat16, including halfway values.
            bits = (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
        }
    };

    // All strides count scalar elements. Zero strides broadcast either axis.
    struct MatMulStride
    {
        int depth;
        int channel;

        __device__ int offset(int d, int c) const
        {
            return d * depth + c * channel;
        }
    };

    static MatMulStride matmul_stride(const CudaMat& input)
    {
        if (input.dims == 3)
            return {input.c > 1 ? (int)input.cstep : 0, 0};
        return {input.d > 1 ? input.w * input.h : 0, input.c > 1 ? (int)input.cstep : 0};
    }

    struct MatMulShape
    {
        int M, N, K;
        int depth, count;
        MatMulStride a, b, out;
        bool transB;

        __device__ __forceinline__ void batch_indices(unsigned int batch, int& d, int& c) const
        {
            // A single channel includes all 2D and 3D products.
            c = count == depth ? 0 : batch / depth;
            d = batch - c * depth;
        }
    };

    template<typename T>
    static __global__ void matmul_small_kernel(const T* A, const T* B, T* output, MatMulShape s)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= s.M * s.N)
            return;

        const int row = index / s.N;
        const int col = index % s.N;
        for (unsigned int batch = blockIdx.y; batch < s.count; batch += gridDim.y)
        {
            int d, c;
            s.batch_indices(batch, d, c);
            const T* a = A + s.a.offset(d, c) + row * s.K;
            const T* b = B + s.b.offset(d, c) + (s.transB ? col * s.K : col);
            const int stride = s.transB ? 1 : s.N;
            float sum = 0.f;
            #pragma unroll 4
            for (int k = 0; k < s.K; k++)
                sum += (float)a[k] * (float)b[k * stride];
            output[s.out.offset(d, c) + index] = sum;
        }
    }

    // Untransposed row-vector product. Each warp reads 32 consecutive
    // columns of B and contributes a different subset of the K rows.
    template<int warps, typename T>
    static __global__ void matmul_row_kernel(const T* A, const T* B, T* output, MatMulShape s)
    {
        __shared__ float partial[warps][32];
        const int lane = threadIdx.x;
        const int warp = threadIdx.y;
        const int col = blockIdx.x * 32 + lane;
        for (unsigned int batch = blockIdx.y; batch < s.count; batch += gridDim.y)
        {
            int d, c;
            s.batch_indices(batch, d, c);
            float sum = 0.f;
            if (col < s.N)
            {
                const T* a = A + s.a.offset(d, c);
                const T* b = B + s.b.offset(d, c) + col;
                float sums[4] = {};
                unsigned int k = warp;
                for (; k + 3 * warps < s.K; k += 4 * warps)
                {
                    #pragma unroll
                    for (int i = 0; i < 4; i++)
                    {
                        const unsigned int row = k + i * warps;
                        sums[i] += (float)a[row] * (float)b[row * s.N];
                    }
                }
                sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
                for (; k < s.K; k += warps)
                    sum += (float)a[k] * (float)b[k * s.N];
            }

            // Even the lanes outside the last column tile reach the barriers.
            partial[warp][lane] = sum;
            __syncthreads();
            if (warp == 0 && col < s.N)
            {
                #pragma unroll
                for (int i = 1; i < warps; i++)
                    sum += partial[i][lane];
                output[s.out.offset(d, c) + col] = sum;
            }
            if (batch + gridDim.y < s.count)
                __syncthreads();
        }
    }

    // A warp reads one dot product in parallel when both operands are
    // contiguous along K. The bounds check is uniform across the warp.
    template<bool packed, typename T>
    static __global__ void matmul_dot_kernel(const T* A, const T* B, T* output, MatMulShape s)
    {
        const int index = blockIdx.x * blockDim.y + threadIdx.y;
        if (index >= s.M * s.N)
            return;

        const int row = s.N == 1 ? index : s.M == 1 ? 0 : index / s.N;
        const int col = index - row * s.N;
        for (unsigned int batch = blockIdx.y; batch < s.count; batch += gridDim.y)
        {
            int d, c;
            s.batch_indices(batch, d, c);
            const T* a = A + s.a.offset(d, c) + row * s.K;
            const T* b = B + s.b.offset(d, c) + col * s.K;
            float sum = 0.f;
            if constexpr (packed)
            {
                const float4* av = reinterpret_cast<const float4*>(a);
                const float4* bv = reinterpret_cast<const float4*>(b);
                float4 acc = {};
                #pragma unroll 2
                for (unsigned int k = threadIdx.x; k < s.K / 4; k += 32)
                {
                    const float4 x = av[k];
                    const float4 y = bv[k];
                    acc.x += x.x * y.x;
                    acc.y += x.y * y.y;
                    acc.z += x.z * y.z;
                    acc.w += x.w * y.w;
                }
                sum = (acc.x + acc.y) + (acc.z + acc.w);
            }
            else
            {
                #pragma unroll 4
                for (unsigned int k = threadIdx.x; k < s.K; k += 32)
                    sum += (float)a[k] * (float)b[k];
            }

            #pragma unroll
            for (int delta = 16; delta > 0; delta >>= 1)
                sum += __shfl_down_sync(0xffffffffu, sum, delta);
            if (threadIdx.x == 0)
                output[s.out.offset(d, c) + index] = sum;
        }
    }

    // Complete FP32 tiles use one vector load from each operand per thread.
    // Alternate two shared tiles so one barrier covers both publication of
    // the current tile and completion of the preceding tile's reads.
    template<bool transB, int Tile>
    static __global__ void matmul_tiled_fp32_kernel(const float* A, const float* B, float* output, MatMulShape s)
    {
        constexpr int rows = Tile / 8;
        constexpr int vectors = Tile / 4;
        __shared__ float left[2][16][Tile + 2];
        __shared__ __align__(16) float right[2][16][transB ? Tile + 2 : Tile];
        const int tid = threadIdx.x;
        const int row = blockIdx.y * Tile;
        const int col = blockIdx.x * Tile;
        const int line = tid / 4;
        const int k4 = tid % 4;
        const int x = tid % (Tile / 2);
        const int y = tid / (Tile / 2);
        int d, c;
        s.batch_indices(blockIdx.z, d, c);
        const float4* a = reinterpret_cast<const float4*>(A + s.a.offset(d, c) + (row + line) * s.K) + k4;
        const float4* b = reinterpret_cast<const float4*>(B + s.b.offset(d, c));
        if constexpr (transB)
            b += (col + line) * (s.K / 4) + k4;
        else
            b += (tid / vectors) * (s.N / 4) + col / 4 + tid % vectors;

        float4 av = *a;
        float4 bv = *b;
        float2 sums[rows] = {};
        for (int base = 0; base < s.K; base += 16)
        {
            const int slot = (base / 16) & 1;
            // Two padding words keep the transposed vector stores in
            // different banks for each of the eight lines in a warp.
            left[slot][4 * k4][line] = av.x;
            left[slot][4 * k4 + 1][line] = av.y;
            left[slot][4 * k4 + 2][line] = av.z;
            left[slot][4 * k4 + 3][line] = av.w;
            if constexpr (transB)
            {
                right[slot][4 * k4][line] = bv.x;
                right[slot][4 * k4 + 1][line] = bv.y;
                right[slot][4 * k4 + 2][line] = bv.z;
                right[slot][4 * k4 + 3][line] = bv.w;
            }
            else
                reinterpret_cast<float4*>(right[slot][tid / vectors])[tid % vectors] = bv;

            __syncthreads();
            if (base + 16 < s.K)
            {
                av = a[(base + 16) / 4];
                bv = b[transB ? (base + 16) / 4 : (base + 16) * (s.N / 4)];
            }
            #pragma unroll
            for (int k = 0; k < 16; k++)
            {
                const float b0 = right[slot][k][2 * x];
                const float b1 = right[slot][k][2 * x + 1];
                #pragma unroll
                for (int i = 0; i < rows; i++)
                {
                    const float a0 = left[slot][k][y + 8 * i];
                    sums[i].x += a0 * b0;
                    sums[i].y += a0 * b1;
                }
            }
        }
        float2* out = reinterpret_cast<float2*>(output + s.out.offset(d, c) + (row + y) * s.N + col);
        #pragma unroll
        for (int i = 0; i < rows; i++)
            out[i * 8 * (s.N / 2) + x] = sums[i];
    }

    // Each thread accumulates R x R results and reuses each input R times.
    // Both B orientations load contiguous rows into the same shared layout.
    template<int R, typename T>
    static __global__ void matmul_kernel(const T* A, const T* B, T* output, MatMulShape s, int tiles_n)
    {
        const int tile = 16 * R;
        // A warp covers two rows of 16 lanes. Two padding elements put
        // adjacent rows in disjoint banks during transposed stores.
        __shared__ float left[16][tile + 2];
        __shared__ float right[16][tile + 2];
        const int x = threadIdx.x;
        const int y = threadIdx.y;
        const int row = (blockIdx.x / tiles_n) * tile;
        const int col = (blockIdx.x % tiles_n) * tile;
        const int bx = s.transB ? y : x;
        const int bk = s.transB ? x : y;

        for (unsigned int batch = blockIdx.y; batch < s.count; batch += gridDim.y)
        {
            int d, c;
            s.batch_indices(batch, d, c);
            const T* a = A + s.a.offset(d, c);
            const T* b = B + s.b.offset(d, c);
            T* out = output + s.out.offset(d, c);
            float sums[R][R] = {};
            for (unsigned int base = 0; base < s.K; base += 16)
            {
                #pragma unroll
                for (int t = 0; t < R; t++)
                {
                    const int i = row + y + 16 * t;
                    const int j = col + bx + 16 * t;
                    const unsigned int ka = base + x;
                    const unsigned int kb = base + bk;
                    left[x][y + 16 * t] = i < s.M && ka < s.K ? (float)a[i * s.K + ka] : 0.f;
                    right[bk][bx + 16 * t] = j < s.N && kb < s.K ? (float)b[s.transB ? j * s.K + kb : kb * s.N + j] : 0.f;
                }
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < 16; k++)
                {
                    #pragma unroll
                    for (int i = 0; i < R; i++)
                    {
                        #pragma unroll
                        for (int j = 0; j < R; j++)
                            sums[i][j] += left[k][y + 16 * i] * right[k][x + 16 * j];
                    }
                }
                __syncthreads();
            }

            #pragma unroll
            for (int i = 0; i < R; i++)
            {
                #pragma unroll
                for (int j = 0; j < R; j++)
                {
                    const int m = row + y + 16 * i;
                    const int n = col + x + 16 * j;
                    if (m < s.M && n < s.N)
                        out[m * s.N + n] = sums[i][j];
                }
            }
        }
    }

#if __CUDA_ARCH__ >= 700
    // WMMA requires 32-byte aligned bases and strides in multiples of
    // eight 16-bit elements. Stage partial tiles and misaligned views.
    template<bool aligned, typename Fragment, typename T>
    static __device__ __forceinline__ void matmul_load_fragment(Fragment& fragment, const T* input, int h, int w,
                                                               int row, int col, T* scratch)
    {
        if constexpr (!aligned)
        {
            if (row > h - 16 || col > w - 16 || w % 8 != 0 || (uintptr_t)input % 32 != 0)
            {
                #pragma unroll 2
                for (int i = threadIdx.x; i < 256; i += 32)
                {
                    const int m = row + i / 16;
                    const int n = col + i % 16;
                    scratch[i] = m < h && n < w ? input[m * w + n] : T(0.f);
                }
                __syncwarp();
                nvcuda::wmma::load_matrix_sync(fragment, scratch, 16);
                __syncwarp();
                return;
            }
        }

        // Both coordinates are multiples of 16.
        nvcuda::wmma::load_matrix_sync(fragment, input + row * w + col, w);
    }

    // Use one fragment per operand for arbitrary shapes. Aligned, complete
    // tiles reuse two fragments per operand to compute a 32 x 32 result.
    template<bool transB, int R, bool split_k, typename T, typename Out>
    static __device__ __forceinline__ void matmul_tensor_warp(const T* A, const T* B, Out* output, MatMulShape s, int tiles_n)
    {
        namespace wmma = nvcuda::wmma;
        using BLayout = typename std::conditional<transB, wmma::col_major, wmma::row_major>::type;
        const int tile = 16 * R;
        __shared__ __align__(32) T scratch[4][256];
        __shared__ __align__(32) float result[4][tile * tile];
        const int warp = threadIdx.y;
        const int index = split_k ? blockIdx.x : blockIdx.x * blockDim.y + warp;
        const int tile_m = index / tiles_n;
        if (tile_m > (s.M - 1) / tile)
            return;
        const int row = tile_m * tile;
        const int col = (index % tiles_n) * tile;

        for (unsigned int batch = blockIdx.y; batch < s.count; batch += gridDim.y)
        {
            int d, c;
            s.batch_indices(batch, d, c);
            const T* a = A + s.a.offset(d, c);
            const T* b = B + s.b.offset(d, c);
            Out* out = output + s.out.offset(d, c);

            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[R][R];
            #pragma unroll
            for (int i = 0; i < R; i++)
            {
                #pragma unroll
                for (int j = 0; j < R; j++)
                    wmma::fill_fragment(acc[i][j], 0.f);
            }

            // One block shares a long vector product across its four warps.
            for (unsigned int k = split_k ? warp * 16 : 0; k < s.K; k += split_k ? 64 : 16)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> left[R];
                wmma::fragment<wmma::matrix_b, 16, 16, 16, T, BLayout> right[R];
                #pragma unroll
                for (int i = 0; i < R; i++)
                {
                    matmul_load_fragment<R == 2>(left[i], a, s.M, s.K, row + i * 16, k, scratch[warp]);
                    if (transB)
                        matmul_load_fragment<R == 2>(right[i], b, s.N, s.K, col + i * 16, k, scratch[warp]);
                    else
                        matmul_load_fragment<R == 2>(right[i], b, s.K, s.N, k, col + i * 16, scratch[warp]);
                }

                #pragma unroll
                for (int i = 0; i < R; i++)
                {
                    #pragma unroll
                    for (int j = 0; j < R; j++)
                        wmma::mma_sync(acc[i][j], left[i], right[j], acc[i][j]);
                }
            }

            #pragma unroll
            for (int i = 0; i < R; i++)
            {
                #pragma unroll
                for (int j = 0; j < R; j++)
                    wmma::store_matrix_sync(result[warp] + i * 16 * tile + j * 16, acc[i][j], tile, wmma::mem_row_major);
            }
            if (split_k)
            {
                __syncthreads();
                const int pos = row + col + threadIdx.x;
                if (warp == 0 && threadIdx.x < 16 && pos < s.M * s.N)
                {
                    const int i = s.M == 1 ? threadIdx.x : threadIdx.x * 16;
                    out[pos] = (result[0][i] + result[1][i]) + (result[2][i] + result[3][i]);
                }
                __syncthreads();
                continue;
            }

            __syncwarp();
            const int x = threadIdx.x % tile;
            const int n = col + x;
            if (n < s.N)
            {
                for (int i = threadIdx.x / tile; i < tile && row + i < s.M; i += 32 / tile)
                    out[(row + i) * s.N + n] = result[warp][i * tile + x];
            }
            __syncwarp();
        }
    }
#endif // __CUDA_ARCH__ >= 700

#if __CUDA_ARCH__ >= 800
    // Replicate the vector across MMA columns. The other operand either
    // has contiguous K rows, or is an untransposed K by N matrix.
    template<bool bf16, bool contiguous_k>
    static __device__ __forceinline__ void matmul_tensor_vector(const void* A, const void* B, void* output, MatMulShape s)
    {
        using Out = typename std::conditional<bf16, MatMulBFloat16, __half>::type;
        const int lane = threadIdx.x;
        const int warp = threadIdx.y;
        const int group = lane / 4;
        const int pair = lane % 4;
        const int width = s.K / 2;
        const unsigned int* matrix = static_cast<const unsigned int*>(s.N == 1 ? A : B);
        matrix += contiguous_k ? (blockIdx.x * 16 + group) * width : blockIdx.x * 8 + group;
        const unsigned int* vector = static_cast<const unsigned int*>(s.N == 1 ? B : A);
        float d[4] = {};
        // Match the four-way K partition of the general WMMA reduction.
        #pragma unroll 2
        for (int k = warp * 8 + pair; k < width; k += 32)
        {
            unsigned int a0, a1, a2, a3;
            if constexpr (contiguous_k)
            {
                a0 = matrix[k];
                a1 = matrix[k + 8 * width];
                a2 = matrix[k + 4];
                a3 = matrix[k + 8 * width + 4];
            }
            else
            {
                // Eight groups read adjacent pairs of columns. Transpose two
                // 2x2 blocks in registers so each MMA row follows K in order.
                const unsigned int* row = matrix + k * s.N;
                const int stride = s.N / 2;
                const unsigned int x = row[0];
                const unsigned int y = row[stride];
                const unsigned int z = row[8 * stride];
                const unsigned int w = row[9 * stride];
                a0 = __byte_perm(x, y, 0x5410);
                a1 = __byte_perm(x, y, 0x7632);
                a2 = __byte_perm(z, w, 0x5410);
                a3 = __byte_perm(z, w, 0x7632);
            }
            const unsigned int b0 = vector[k];
            const unsigned int b1 = vector[k + 4];
            if constexpr (bf16)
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

        // Only column zero is needed, one lane in each four-lane group.
        __shared__ float partial[4][16];
        if (pair == 0)
        {
            partial[warp][contiguous_k ? group : 2 * group] = d[0];
            partial[warp][contiguous_k ? group + 8 : 2 * group + 1] = d[2];
        }
        __syncthreads();
        if (warp == 0 && lane < 16)
            static_cast<Out*>(output)[blockIdx.x * 16 + lane] = (partial[0][lane] + partial[1][lane]) + (partial[2][lane] + partial[3][lane]);
    }
#endif // __CUDA_ARCH__ >= 800

    template<bool bf16, bool transB, int R, bool split_k>
    static __global__ void matmul_tensor_kernel(const void* A, const void* B, void* output, MatMulShape s, int tiles_n)
    {
#if __CUDA_ARCH__ >= 800
        if constexpr (split_k)
        {
            if (s.count == 1 && ((s.M * s.N | s.K) & 15) == 0 && (((uintptr_t)A | (uintptr_t)B) & 3) == 0)
            {
                matmul_tensor_vector<bf16, transB>(A, B, output, s);
                return;
            }
        }
        if (bf16)
        {
            matmul_tensor_warp<transB, R, split_k>(static_cast<const __nv_bfloat16*>(A), static_cast<const __nv_bfloat16*>(B),
                                                   static_cast<MatMulBFloat16*>(output), s, tiles_n);
            return;
        }
#endif
#if __CUDA_ARCH__ >= 700
        if (!bf16)
        {
            matmul_tensor_warp<transB, R, split_k>(static_cast<const __half*>(A), static_cast<const __half*>(B),
                                                   static_cast<__half*>(output), s, tiles_n);
            return;
        }
#endif
        // The host dispatch also checks the virtual architecture of the loaded image.
        __trap();
    }

    int matmul_cuda_operation(size_t elemsize, const Option& opt, MatMulCudaOperation& operation)
    {
        operation = MatMulCudaOperation::FP32;
        if (elemsize != 4u && !(elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA MatMul forward failed  invalid storage for operation selection");
            return -1;
        }

        const bool bf16 = opt.use_bf16_storage;
        if (elemsize != 2u || !opt.use_cooperative_matrix || (!bf16 && !opt.use_fp16_arithmetic))
            return 0;

        int device;
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MatMul forward failed  device query failed  %s", cudaGetErrorString(err));
            return -1;
        }

        // The loaded WMMA image is independent of matrix shape and stream.
        // Keep FP16 and BF16 capability checks separate across device changes.
        struct DeviceOperation
        {
            int device = -1;
            MatMulCudaOperation operation = MatMulCudaOperation::FP32;
        };
        static thread_local DeviceOperation cache[2];
        DeviceOperation& cached = cache[bf16 ? 1 : 0];
        if (cached.device == device)
        {
            operation = cached.operation;
            return 0;
        }

        int major;
        err = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MatMul forward failed  device capability query failed  %s", cudaGetErrorString(err));
            return -1;
        }

        const int required = bf16 ? 8 : 7;
        if (major < required)
            return 0;

        // A newer device can JIT an older PTX image without BF16 instructions.
        // Both B layouts are built together for the same virtual architecture.
        cudaFuncAttributes attr;
        err = bf16 ? cudaFuncGetAttributes(&attr, matmul_tensor_kernel<true, false, 1, false>)
                   : cudaFuncGetAttributes(&attr, matmul_tensor_kernel<false, false, 1, false>);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MatMul forward failed  tensor kernel query failed  %s", cudaGetErrorString(err));
            return -1;
        }
        if (attr.ptxVersion >= required * 10)
            operation = bf16 ? MatMulCudaOperation::BF16 : MatMulCudaOperation::FP16;
        cached.device = device;
        cached.operation = operation;
        return 0;
    }

    static int matmul_check_launch()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MatMul forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<bool bf16, int R, bool split_k = false>
    static int launch_matmul_tensor_tiles(const CudaMat& A, const CudaMat& B, CudaMat& output_blob, const MatMulShape& s, cudaStream_t stream)
    {
        const int tile = 16 * R;
        const int tiles_n = (s.N - 1) / tile + 1;
        const int tiles = tiles_n * ((s.M - 1) / tile + 1);
        // Distribute small grids across more SMs. Split-K always reduces
        // four partials per block, independently of the output grid size.
        const size_t total_tiles = (size_t)tiles * s.count;
        const int warps = total_tiles <= 128 ? 1 : total_tiles <= 384 ? 2 : 4;
        const dim3 threads_per_block(32, split_k ? 4 : tiles < warps ? tiles : warps);
        const dim3 blocks_per_grid(split_k ? tiles : (tiles - 1) / threads_per_block.y + 1, s.count > 65535 ? 65535 : s.count);
        // A single output column always reads a contiguous K-vector.
        if (s.transB || s.N == 1)
            matmul_tensor_kernel<bf16, true, R, split_k><<<blocks_per_grid, threads_per_block, 0, stream>>>(A.gpu_data, B.gpu_data, output_blob.gpu_data, s, tiles_n);
        else
            matmul_tensor_kernel<bf16, false, R, split_k><<<blocks_per_grid, threads_per_block, 0, stream>>>(A.gpu_data, B.gpu_data, output_blob.gpu_data, s, tiles_n);
        return matmul_check_launch();
    }

    template<bool bf16>
    static int launch_matmul_tensor(const CudaMat& A, const CudaMat& B, CudaMat& output_blob, const MatMulShape& s, cudaStream_t stream)
    {
        if ((s.M == 1 || s.N == 1) && s.K >= 128)
            return launch_matmul_tensor_tiles<bf16, 1, true>(A, B, output_blob, s, stream);

        // Every per-batch base must meet the 32-byte WMMA alignment.
        const int stride_bits = s.a.depth | s.a.channel | s.b.depth | s.b.channel;
        if (s.M * s.N * s.count >= 128 * 32 * 32 && s.M % 32 == 0 && s.N % 32 == 0 && s.K % 16 == 0 && stride_bits % 16 == 0
            && (uintptr_t)A.gpu_data % 32 == 0 && (uintptr_t)B.gpu_data % 32 == 0)
            return launch_matmul_tensor_tiles<bf16, 2>(A, B, output_blob, s, stream);
        return launch_matmul_tensor_tiles<bf16, 1>(A, B, output_blob, s, stream);
    }

    template<typename T>
    static int launch_matmul(const CudaMat& A, const CudaMat& B, CudaMat& output_blob, const MatMulShape& s, cudaStream_t stream)
    {
        const T* a = static_cast<const T*>(A.gpu_data);
        const T* b = static_cast<const T*>(B.gpu_data);
        T* out = static_cast<T*>(output_blob.gpu_data);
        const int batches = s.count > 65535 ? 65535 : s.count;
        const bool dot = (s.K >= 16 && (s.N == 1 || (s.transB && s.M == 1)))
                         || (s.K >= 64 && s.transB && s.M * s.N <= 512);
        if constexpr (std::is_same<T, float>::value)
        {
            // Views and independently broadcast batches must retain float4
            // alignment at every row start.
            const int strides = s.a.depth | s.a.channel | s.b.depth | s.b.channel;
            const bool aligned = ((s.K | strides) & 3) == 0 && (((uintptr_t)a | (uintptr_t)b) & 15) == 0;
            if (aligned && dot && s.K >= 128)
            {
                const dim3 threads_per_block(32, 4);
                const dim3 blocks_per_grid((s.M * s.N - 1) / threads_per_block.y + 1, batches);
                matmul_dot_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(a, b, out, s);
                return matmul_check_launch();
            }
            // A custom allocator may return a scalar-aligned output. The
            // tile width already keeps every row and column offset even.
            if (aligned && !dot && ((s.M | s.N | s.K) & 15) == 0 && s.M / 16 <= 65535 && s.count <= 65535
                && (uintptr_t)out % alignof(float2) == 0 && ((s.out.depth | s.out.channel) & 1) == 0)
            {
                const bool large = ((s.M | s.N) & 31) == 0 && s.M * s.N * s.count >= 128 * 32 * 32;
                const int tile = large ? 32 : 16;
                const int threads_per_block = tile * 4;
                const dim3 blocks_per_grid(s.N / tile, s.M / tile, s.count);
                auto kernel = large ? (s.transB ? matmul_tiled_fp32_kernel<true, 32> : matmul_tiled_fp32_kernel<false, 32>)
                                    : (s.transB ? matmul_tiled_fp32_kernel<true, 16> : matmul_tiled_fp32_kernel<false, 16>);
                kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(a, b, out, s);
                return matmul_check_launch();
            }
        }
        if (dot)
        {
            const dim3 threads_per_block(32, 4);
            const dim3 blocks_per_grid((s.M * s.N - 1) / threads_per_block.y + 1, batches);
            matmul_dot_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(a, b, out, s);
        }
        else if (std::is_same<T, float>::value && s.M == 1 && !s.transB && s.K >= 128)
        {
            constexpr int warps = 8;
            const dim3 threads_per_block(32, warps);
            const dim3 blocks_per_grid((s.N - 1) / 32 + 1, batches);
            matmul_row_kernel<warps><<<blocks_per_grid, threads_per_block, 0, stream>>>(a, b, out, s);
        }
        else if (s.M * s.N <= 512 || s.K <= 16 || s.M == 1 || s.N == 1)
        {
            const int threads_per_block = 128;
            const dim3 blocks_per_grid((s.M * s.N - 1) / threads_per_block + 1, batches);
            matmul_small_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(a, b, out, s);
        }
        else
        {
            // Larger tiles reduce global reads for dense products. Keep
            // smaller tiles when there are too few blocks to fill the GPU.
            const bool large = s.M >= 64 && s.N >= 64 && s.K >= 64 && s.M * s.N * batches >= 48 * 64 * 64;
            const int tile = large ? 64 : 32;
            const int tiles_n = (s.N - 1) / tile + 1;
            const dim3 threads_per_block(16, 16);
            const dim3 blocks_per_grid(tiles_n * ((s.M - 1) / tile + 1), batches);
            if (large)
                matmul_kernel<4><<<blocks_per_grid, threads_per_block, 0, stream>>>(a, b, out, s, tiles_n);
            else
                matmul_kernel<2><<<blocks_per_grid, threads_per_block, 0, stream>>>(a, b, out, s, tiles_n);
        }

        return matmul_check_launch();
    }

    int matmul_cuda(const CudaMat& A, const CudaMat& B, CudaMat& output_blob, int N, int depth, int channels, bool transB, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA MatMul forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        // Only a 3D matrix product stores the depth axis as padded channels.
        // A 4D product with a vector has a 3D output with depth along rows.
        const bool padded_depth = output_blob.dims == 3 && A.dims != 1 && B.dims != 1;
        const MatMulStride out = {padded_depth ? (int)output_blob.cstep : A.h * N, (int)output_blob.cstep};
        const MatMulShape shape = {A.h, N, A.w, depth, depth * channels, matmul_stride(A), matmul_stride(B), out, transB};
        MatMulCudaOperation operation;
        const int ret = matmul_cuda_operation(A.elemsize, opt, operation);
        if (ret != 0)
            return ret;

        if (operation == MatMulCudaOperation::FP16)
            return launch_matmul_tensor<false>(A, B, output_blob, shape, stream);
        if (operation == MatMulCudaOperation::BF16)
            return launch_matmul_tensor<true>(A, B, output_blob, shape, stream);
        if (A.elemsize == 4u)
        {
            // Keep the single-launch kernels for small, skinny and batched
            // products. For dense 2D matrices, the command owns a cuBLAS
            // handle bound to this stream, including during graph capture.
            if (A.dims == 2 && B.dims == 2 && shape.M >= 128 && N >= 128 && shape.K >= 256 && shape.M * N >= 65536)
            {
                cublasHandle_t handle;
                const int handle_ret = cmd.get_cublas_handle(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
                if (handle_ret != 0)
                {
                    NCNN_LOGE("  *  CUDA MatMul forward failed  get_cublas_handle returned %d", handle_ret);
                    return handle_ret;
                }

                // A row-major product is the column-major product B^T A^T.
                const float one = 1.f;
                const float zero = 0.f;
                const cublasStatus_t status = cublasGemmEx(handle, transB ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N,
                    N, shape.M, shape.K, &one, B.gpu_data, CUDA_R_32F, B.w, A.gpu_data, CUDA_R_32F, A.w,
                    &zero, output_blob.gpu_data, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (status != CUBLAS_STATUS_SUCCESS)
                {
                    NCNN_LOGE("  *  CUDA MatMul forward failed  FP32 cuBLAS product returned status %d", (int)status);
                    return -1;
                }
                return matmul_check_launch();
            }
            return launch_matmul<float>(A, B, output_blob, shape, stream);
        }
        if (opt.use_bf16_storage)
            return launch_matmul<MatMulBFloat16>(A, B, output_blob, shape, stream);
        return launch_matmul<__half>(A, B, output_blob, shape, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
