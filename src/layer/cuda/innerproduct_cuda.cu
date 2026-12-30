// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "innerproduct_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace ncnn {

    static int innerproduct_check_launch()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }


    // Storage only. Match NCNN BF16 rounding, including halfway values.
    template<bool bf16>
    struct InnerProductStorage16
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

    struct InnerProductEpilogue
    {
        const float* bias;
        int activation;
        float param0;
        float param1;

        __device__ float apply(float value, int col) const
        {
            if (bias)
                value += bias[col];
            switch (activation)
            {
            case 1:
                return fmaxf(value, 0.f);
            case 2:
                return value > 0.f ? value : value * param0;
            case 3:
                if (value < param0) value = param0;
                if (value > param1) value = param1;
                return value;
            case 4:
                value = fmaxf(fminf(value, 88.3762627f), -88.3762627f);
                return 1.f / (1.f + expf(-value));
            case 5:
                return value * tanhf(logf(expf(value) + 1.f));
            case 6:
            {
                const float lower = -param1 / param0;
                const float upper = 1.f / param0 + lower;
                if (value < lower) return 0.f;
                if (value > upper) return value;
                return value * (value * param0 + param1);
            }
            default:
                return value;
            }
        }
    };

    template<typename T>
    struct alignas(4 * sizeof(T)) InnerProductInput4
    {
        T x;
        T y;
        T z;
        T w;
    };

    // Strip channel padding once when the same vector feeds many output filters.
    template<typename T>
    static __global__ void innerproduct_compact_kernel(const T* input, T* compact, int k, int spatial, int padding)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < k)
            compact[i] = input[i + (i / spatial) * padding];
    }

    // Keep four weights per thread in both storage formats. Expand before
    // multiplication so that the same FP32 reduction handles every model.
    template<bool stream_weights>
    static __device__ __forceinline__ float4 innerproduct_load4(const float* weights)
    {
        const float4* p = reinterpret_cast<const float4*>(weights);
        return stream_weights ? __ldcs(p) : *p;
    }

    template<bool stream_weights, bool bf16>
    static __device__ __forceinline__ float4 innerproduct_load4(const InnerProductStorage16<bf16>* weights)
    {
        const ushort4* p = reinterpret_cast<const ushort4*>(weights);
        const ushort4 values = stream_weights ? __ldcs(p) : *p;
        using Weight = InnerProductStorage16<bf16>;
        return make_float4(Weight{values.x}, Weight{values.y}, Weight{values.z}, Weight{values.w});
    }

    // Share activation loads and conversions across groups of dense filters.
    // Pooling's 1x1 channels may have padding even when their weights are dense.
    template<bool vectorized, bool stream_weights = false, int filters = 1, typename T, typename W>
    static __global__ void innerproduct_vector_kernel(const T* input, const W* weights, T* output, int k,
                                               int spatial, int cstep, InnerProductEpilogue epilogue)
    {
        const int col = blockIdx.x * filters;
        const int lane = threadIdx.x;
        weights += (size_t)col * k;
        float sums[filters] = {};

        if (vectorized)
        {
            // Stream long, single-use filters while keeping the input hot.
            #pragma unroll 2
            for (int i = lane; i < k / 4; i += blockDim.x)
            {
                float4 x;
                if (stream_weights || cstep == spatial)
                {
                    const InnerProductInput4<T> v = reinterpret_cast<const InnerProductInput4<T>*>(input)[i];
                    x = make_float4(v.x, v.y, v.z, v.w);
                }
                else
                {
                    const T* p = input + (size_t)i * 4 * cstep;
                    x = make_float4(p[0], p[cstep], p[2 * cstep], p[3 * cstep]);
                }
                #pragma unroll
                for (int f = 0; f < filters; f++)
                {
                    const float4 w = innerproduct_load4<stream_weights>(weights + (size_t)f * k + 4 * i);
                    sums[f] += x.x * w.x;
                    sums[f] += x.y * w.y;
                    sums[f] += x.z * w.z;
                    sums[f] += x.w * w.w;
                }
            }
        }
        else if (spatial == cstep)
        {
            #pragma unroll 4
            for (unsigned int i = lane; i < k; i += blockDim.x)
                sums[0] += (float)input[i] * (float)weights[i];
        }
        else
        {
            // Increment both logical and physical indices to skip channel padding.
            int offset = lane % spatial;
            size_t pos = (size_t)(lane / spatial) * cstep + offset;
            const int remainder = blockDim.x % spatial;
            const int stride = blockDim.x / spatial * cstep + remainder;
            for (int i = lane; i < k; i += blockDim.x)
            {
                sums[0] += (float)input[pos] * (float)weights[i];
                pos += stride;
                offset += remainder;
                if (offset >= spatial)
                {
                    offset -= spatial;
                    pos += cstep - spatial;
                }
            }
        }

        const int warp = lane / 32;
        const int tid = lane % 32;
        __shared__ float partial[filters][8];
        #pragma unroll
        for (int f = 0; f < filters; f++)
        {
            #pragma unroll
            for (int shift = 16; shift > 0; shift >>= 1)
                sums[f] += __shfl_down_sync(0xffffffff, sums[f], shift);
            if (tid == 0)
                partial[f][warp] = sums[f];
        }
        __syncthreads();

        // Up to eight warp sums per filter. The first warps finish in parallel.
        if (warp < filters)
        {
            float sum = tid < blockDim.x / 32 ? partial[warp][tid] : 0.f;
            #pragma unroll
            for (int shift = 4; shift > 0; shift >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, shift);
            if (tid == 0)
                output[col + warp] = epilogue.apply(sum, col + warp);
        }
    }

    // For 2-8 dense rows, each block reuses one filter across all input rows.
    template<int rows, bool vectorized, typename T, typename W>
    static __global__ void innerproduct_small_matrix_kernel(const T* __restrict__ input, const W* __restrict__ weights,
                                                            T* output, int n, int k, InnerProductEpilogue epilogue)
    {
        const int col = blockIdx.x;
        const int tid = threadIdx.x;
        weights += (size_t)col * k;
        float sums[rows] = {};

        if (vectorized)
        {
            #pragma unroll 2
            for (int i = tid; i < k / 4; i += blockDim.x)
            {
                const float4 w = innerproduct_load4<false>(weights + 4 * i);
                #pragma unroll
                for (int r = 0; r < rows; r++)
                {
                    const InnerProductInput4<T> x = reinterpret_cast<const InnerProductInput4<T>*>(input + (size_t)r * k)[i];
                    sums[r] += x.x * w.x;
                    sums[r] += x.y * w.y;
                    sums[r] += x.z * w.z;
                    sums[r] += x.w * w.w;
                }
            }
        }
        else
        {
            #pragma unroll 4
            for (unsigned int i = tid; i < k; i += blockDim.x)
            {
                const float w = weights[i];
                #pragma unroll
                for (int r = 0; r < rows; r++)
                    sums[r] += input[(size_t)r * k + i] * w;
            }
        }

        const int lane = tid % 32;
        const int warp = tid / 32;
        __shared__ float partial[rows][8];
        #pragma unroll
        for (int r = 0; r < rows; r++)
        {
            #pragma unroll
            for (int shift = 16; shift > 0; shift >>= 1)
                sums[r] += __shfl_down_sync(0xffffffff, sums[r], shift);
            if (lane == 0)
                partial[r][warp] = sums[r];
        }
        __syncthreads();

        // One warp per input row reduces the block's four or eight partial sums.
        if (warp < rows)
        {
            float sum = lane < blockDim.x / 32 ? partial[warp][lane] : 0.f;
            #pragma unroll
            for (int shift = 4; shift > 0; shift >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, shift);
            if (lane == 0)
                output[(size_t)warp * n + col] = epilogue.apply(sum, col);
        }
    }

    template<int rows, typename T, typename W>
    static int launch_innerproduct_small_matrix(const T* input, const W* weights, T* output, int n, int k, InnerProductEpilogue epilogue, cudaStream_t stream)
    {
        // The final reduction assigns one warp to each input row.
        const int threads_per_block = rows <= 4 && k < 8192 ? 128 : 256;
        const int blocks_per_grid = n;
        if (k % 4 == 0 && (uintptr_t)input % alignof(InnerProductInput4<T>) == 0 && (uintptr_t)weights % alignof(InnerProductInput4<W>) == 0)
            innerproduct_small_matrix_kernel<rows, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, weights, output, n, k, epilogue);
        else
            innerproduct_small_matrix_kernel<rows, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, weights, output, n, k, epilogue);
        return innerproduct_check_launch();
    }

    template<typename T, typename Acc>
    static __device__ __forceinline__ void innerproduct_stage4(const T* src, Acc* dst)
    {
        const auto v = *reinterpret_cast<const InnerProductInput4<T>*>(src);
        dst[0] = v.x;
        dst[1] = v.y;
        dst[2] = v.z;
        dst[3] = v.w;
    }

    // A 16x16 output tile reuses 32 input columns per barrier pair.
    // Each thread accumulates two rows by two columns in registers.
    // The odd shared stride keeps the 16 filter reads in distinct banks.
    template<typename T, typename W, typename Out>
    static __global__ void innerproduct_tiled_kernel(const T* input, const W* weights, Out* output, int n, int k,
                                                    InnerProductEpilogue epilogue, const float* descales)
    {
        using Acc = typename std::conditional<sizeof(T) == 1, int, float>::type;
        __shared__ Acc a[16][33];
        __shared__ Acc b[16][33];
        const int row = blockIdx.y * 16;
        const int col = blockIdx.x * 16;
        const int y = threadIdx.x / 8;
        const int x = threadIdx.x % 8;
        const int offset = x * 4;
        input += (size_t)(row + y) * k + offset;
        weights += (size_t)(col + y) * k + offset;
        Acc sums[2][2] = {};
        for (int start = 0; start < k; start += 32)
        {
            #pragma unroll
            for (int i = 0; i < 2; ++i)
            {
                const size_t pos = (size_t)i * 8 * k + start;
                innerproduct_stage4(input + pos, &a[y + i * 8][offset]);
                innerproduct_stage4(weights + pos, &b[y + i * 8][offset]);
            }
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 32; ++j)
            {
                sums[0][0] += a[y][j] * b[x][j];
                sums[0][1] += a[y][j] * b[x + 8][j];
                sums[1][0] += a[y + 8][j] * b[x][j];
                sums[1][1] += a[y + 8][j] * b[x + 8][j];
            }
            __syncthreads();
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                const int p = col + x + 8 * j;
                float value = (float)sums[i][j];
                if constexpr (sizeof(T) == 1)
                    value = __fmul_rn(value, descales[p]);
                output[(size_t)(row + y + 8 * i) * n + p] = epilogue.apply(value, p);
            }
        }
    }

    static bool innerproduct_full_tiles(const CudaMat& input, const CudaMat& output, int k)
    {
        return output.h % 16 == 0 && output.h / 16 <= 65535 && output.w % 16 == 0 && k % 32 == 0
               && (input.refcount || (uintptr_t)input.gpu_data % (4 * input.elemsize) == 0);
    }

    // Matrix inputs reuse each tile of weights across 16 input rows.
    template<typename T, typename W>
    static __global__ void innerproduct_matrix_kernel(const T* input, const W* weights, T* output,
                                               int m, int n, int k, int column_tiles, InnerProductEpilogue epilogue)
    {
        __shared__ float a[16][16];
        __shared__ float w[16][17];
        const int x = threadIdx.x;
        const int y = threadIdx.y;
        const int row = blockIdx.x / column_tiles * 16 + y;
        const int col_start = blockIdx.x % column_tiles * 16;
        const int col = col_start + x;
        const int weight_row = col_start + y;
        float sum = 0.f;
        for (int start = 0; start < k; start += 16)
        {
            const int i = start + x;
            a[y][x] = row < m && i < k ? input[(size_t)row * k + i] : 0.f;
            w[y][x] = weight_row < n && i < k ? weights[(size_t)weight_row * k + i] : 0.f;
            __syncthreads();
            #pragma unroll
            for (int j = 0; j < 16; j++)
                sum += a[y][j] * w[x][j];
            __syncthreads();
        }
        if (row < m && col < n)
            output[(size_t)row * n + col] = epilogue.apply(sum, col);
    }

#if NCNN_INT8
    template<typename T>
    static __global__ void innerproduct_pack_input_kernel(const T* input, signed char* packed, int count,
                                                   int spatial, int cstep, float scale)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const int pos = cstep == spatial ? i : i + (i / spatial) * (cstep - spatial);
        if (sizeof(T) == 1)
            packed[i] = (signed char)input[pos];
        else
            packed[i] = (signed char)roundf(fminf(127.f, fmaxf(-127.f, input[pos] * scale)));
    }

    static int innerproduct_cuda_pack_input(const CudaMat& input, CudaMat& packed, float scale, const Option& opt, cudaStream_t stream)
    {
        const int spatial = input.w * input.h * input.d;
        const int cstep = input.c == 1 ? spatial : (int)input.cstep;
        const int threads_per_block = 256;
        const int blocks_per_grid = (packed.w - 1) / threads_per_block + 1;
        signed char* dst = static_cast<signed char*>(packed.gpu_data);
        if (input.elemsize == 1u)
            innerproduct_pack_input_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const signed char*>(input.gpu_data), dst, packed.w, spatial, cstep, scale);
        else if (input.elemsize == 2u && opt.use_bf16_storage)
            innerproduct_pack_input_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const InnerProductStorage16<true>*>(input.gpu_data), dst, packed.w, spatial, cstep, scale);
        else if (input.elemsize == 2u && opt.use_fp16_storage)
            innerproduct_pack_input_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const InnerProductStorage16<false>*>(input.gpu_data), dst, packed.w, spatial, cstep, scale);
        else
            innerproduct_pack_input_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const float*>(input.gpu_data), dst, packed.w, spatial, cstep, scale);
        return innerproduct_check_launch();
    }

    template<bool packed_dot>
    static __device__ __forceinline__ int innerproduct_warp_dot_int8(const signed char* input, const signed char* weights,
                                                                     int k, int lane, int stride)
    {
        int sum = 0;
#if __CUDA_ARCH__ >= 610
        if (packed_dot)
        {
            for (int i = lane; i < k / 16; i += stride)
            {
                const int4 x = reinterpret_cast<const int4*>(input)[i];
                const int4 w = reinterpret_cast<const int4*>(weights)[i];
                sum = __dp4a(x.x, w.x, sum);
                sum = __dp4a(x.y, w.y, sum);
                sum = __dp4a(x.z, w.z, sum);
                sum = __dp4a(x.w, w.w, sum);
            }
        }
        else
#endif
        if (k % 4 == 0 && (uintptr_t)input % alignof(char4) == 0)
        {
            // Keep the scalar INT32 products when packed arithmetic is disabled.
            #pragma unroll 2
            for (int i = lane; i < k / 4; i += stride)
            {
                const char4 x = reinterpret_cast<const char4*>(input)[i];
                const char4 w = reinterpret_cast<const char4*>(weights)[i];
                sum += (int)x.x * w.x + (int)x.y * w.y + (int)x.z * w.z + (int)x.w * w.w;
            }
        }
        else
        {
            #pragma unroll 4
            for (unsigned int i = lane; i < k; i += stride)
                sum += (int)input[i] * weights[i];
        }
#if __CUDA_ARCH__ >= 800
        sum = __reduce_add_sync(0xffffffffu, sum);
#else
        for (int shift = 16; shift > 0; shift >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, shift);
#endif
        return sum;
    }

    // Quantize one short, contiguous input into shared memory and reuse it
    // across the filters in this block. Each warp owns a complete dot product.
    template<bool packed_dot>
    static __global__ void innerproduct_fused_int8_kernel(const float* input, const signed char* weights, float* output,
                                                          const float* descales, int k, int cols, float scale, InnerProductEpilogue epilogue)
    {
        __shared__ __align__(16) signed char packed[2048];
        #pragma unroll 4
        for (int i = threadIdx.x; i < k; i += blockDim.x)
            packed[i] = (signed char)roundf(fminf(127.f, fmaxf(-127.f, input[i] * scale)));
        __syncthreads();

        const int col = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
        if (col >= cols)
            return;
        const int lane = threadIdx.x % 32;
        const int sum = innerproduct_warp_dot_int8<packed_dot>(packed, weights + (size_t)col * k, k, lane, 32);
        if (lane == 0)
            output[col] = epilogue.apply(__fmul_rn((float)sum, descales[col]), col);
    }

    template<bool packed_dot>
    static __global__ void innerproduct_dot_int8_kernel(const signed char* input, const signed char* weights, float* output,
                                                 const float* descales, int k, int cols, InnerProductEpilogue epilogue)
    {
        const int col = blockIdx.x % cols;
        const int row = blockIdx.x / cols;
        const int lane = threadIdx.x;
        input += (size_t)row * k;
        weights += (size_t)col * k;
        int sum = innerproduct_warp_dot_int8<packed_dot>(input, weights, k, lane, blockDim.x);

        __shared__ int partial[8];
        if (lane % 32 == 0)
            partial[lane / 32] = sum;
        __syncthreads();
        if (lane < 32)
        {
            sum = lane < blockDim.x / 32 ? partial[lane] : 0;
#if __CUDA_ARCH__ >= 800
            sum = __reduce_add_sync(0xffffffffu, sum);
#else
            for (int shift = 4; shift > 0; shift >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, shift);
#endif
            if (lane == 0)
                output[blockIdx.x] = epilogue.apply(__fmul_rn((float)sum, descales[col]), col);
        }
    }

    int innerproduct_cuda_int8(const CudaMat& input, CudaMat& output, const CudaMat& weights, const CudaMat& bias,
                               const CudaMat& descales, int num_input, float input_scale, int activation_type, float param0, float param1, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        const int spatial = input.w * input.h * input.d;
        const bool packed_dot = opt.use_int8_arithmetic && opt.use_int8_storage;
        const signed char* w = static_cast<const signed char*>(weights.gpu_data);
        float* y = static_cast<float*>(output.gpu_data);
        const float* scales = static_cast<const float*>(descales.gpu_data);
        const InnerProductEpilogue epilogue = {static_cast<const float*>(bias.gpu_data), activation_type, param0, param1};
        if (input.elemsize == 4u && output.h == 1 && output.w >= 128 && num_input <= 2048
            && (input.c == 1 || input.cstep == (size_t)spatial))
        {
            const int threads_per_block = 128;
            const int blocks_per_grid = (output.w - 1) / (threads_per_block / 32) + 1;
            auto kernel = packed_dot && num_input % 16 == 0 ? innerproduct_fused_int8_kernel<true> : innerproduct_fused_int8_kernel<false>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float*>(input.gpu_data), w, y, scales, num_input, output.w, input_scale, epilogue);
            return innerproduct_check_launch();
        }

        CudaMat packed;
        const signed char* x = static_cast<const signed char*>(input.gpu_data);
        if (input.elemsize != 1u || (input.c > 1 && input.cstep != (size_t)spatial))
        {
            CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
            if (!allocator)
            {
                NCNN_LOGE("  *  CUDA InnerProduct forward failed  no stream workspace allocator");
                return -100;
            }
            packed.create(num_input * output.h, (size_t)1u, allocator);
            if (packed.empty())
            {
                NCNN_LOGE("  *  CUDA InnerProduct forward failed  quantized input allocation failed");
                return -100;
            }
            const int ret = innerproduct_cuda_pack_input(input, packed, input_scale, opt, stream);
            if (ret != 0)
                return ret;
            x = static_cast<const signed char*>(packed.gpu_data);
        }
        if (!packed_dot && innerproduct_full_tiles(packed.empty() ? input : packed, output, num_input))
        {
            const dim3 blocks_per_grid(output.w / 16, output.h / 16);
            const int threads_per_block = 64;
            innerproduct_tiled_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(x, w, y, output.w, num_input, epilogue, scales);
            return innerproduct_check_launch();
        }
        const int blocks = output.w * output.h;
        if (packed_dot && num_input % 16 == 0)
        {
            const int threads = num_input <= 2048 ? 64 : 256;
            innerproduct_dot_int8_kernel<true><<<blocks, threads, 0, stream>>>(x, w, y, scales, num_input, output.w, epilogue);
        }
        else
            innerproduct_dot_int8_kernel<false><<<blocks, 128, 0, stream>>>(x, w, y, scales, num_input, output.w, epilogue);
        return innerproduct_check_launch();
    }
#endif

    template<typename T, typename W>
    static int launch_innerproduct(const CudaMat& input, CudaMat& output, const W* w, const CudaMat& bias,
                          int num_input, int activation_type, float param0, float param1, const Option& opt, cudaStream_t stream)
    {
        const T* x = static_cast<const T*>(input.gpu_data);
        T* y = static_cast<T*>(output.gpu_data);
        const InnerProductEpilogue epilogue = {static_cast<const float*>(bias.gpu_data), activation_type, param0, param1};
        if (output.h == 1)
        {
            const int spatial = input.w * input.h * input.d;
            int cstep = input.c == 1 ? spatial : (int)input.cstep;
            const int threads_per_block = num_input <= 512 ? 128 : 256;
            CudaMat compact;
            // Amortize the extra launch over large weight matrices. Keep the
            // direct strided kernel when no stream-ordered pool is available.
            if (opt.workspace_cudaallocator && spatial > 1 && cstep > spatial && num_input % 4 == 0 &&
                output.w >= 128 && (size_t)output.w * num_input >= 4 * 1024 * 1024)
            {
                compact.create(num_input, sizeof(T), opt.workspace_cudaallocator);
                if (compact.empty())
                {
                    NCNN_LOGE("  *  CUDA InnerProduct forward failed  compact input allocation failed");
                    return -100;
                }

                T* dense = static_cast<T*>(compact.gpu_data);
                const int blocks_per_grid = (num_input - 1) / threads_per_block + 1;
                innerproduct_compact_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(x, dense, num_input, spatial, cstep - spatial);
                const int ret = innerproduct_check_launch();
                if (ret != 0)
                    return ret;
                x = dense;
                cstep = spatial;
            }
            // A shifted input can be dense without being aligned for a four-value load.
            if (spatial == cstep && num_input % 4 == 0 && (uintptr_t)x % alignof(InnerProductInput4<T>) != 0)
            {
                innerproduct_vector_kernel<false><<<output.w, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
                return innerproduct_check_launch();
            }
            const bool stream_weights = num_input >= 4096 && (size_t)output.w * num_input >= 4 * 1024 * 1024;
            // For long filters with enough independent blocks, four outputs
            // per block halve the activation reads of the paired kernel.
            if (spatial == cstep && num_input >= 8192 && num_input % 4 == 0 && output.w >= 2048 && output.w % 4 == 0)
            {
                const int blocks_per_grid = output.w / 4;
                innerproduct_vector_kernel<true, true, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
            }
            else if (num_input % 4 == 0 && spatial == cstep && num_input >= 1024 && output.w >= 256 && output.w % 2 == 0)
            {
                const int blocks_per_grid = output.w / 2;
                if (stream_weights)
                    innerproduct_vector_kernel<true, true, 2><<<blocks_per_grid, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
                else
                    innerproduct_vector_kernel<true, false, 2><<<blocks_per_grid, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
            }
            else if (num_input % 4 == 0 && spatial == cstep && stream_weights)
                innerproduct_vector_kernel<true, true><<<output.w, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
            else if (num_input % 4 == 0 && (spatial == cstep || spatial == 1))
                innerproduct_vector_kernel<true><<<output.w, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
            else
                innerproduct_vector_kernel<false><<<output.w, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
            return innerproduct_check_launch();
        }
        else if (output.h == 2)
            return launch_innerproduct_small_matrix<2>(x, w, y, output.w, num_input, epilogue, stream);
        else if (output.h == 3)
            return launch_innerproduct_small_matrix<3>(x, w, y, output.w, num_input, epilogue, stream);
        else if (output.h == 4)
            return launch_innerproduct_small_matrix<4>(x, w, y, output.w, num_input, epilogue, stream);
        else if (output.h <= 8 && num_input >= 512)
        {
            if (output.h == 5)
                return launch_innerproduct_small_matrix<5>(x, w, y, output.w, num_input, epilogue, stream);
            if (output.h == 6)
                return launch_innerproduct_small_matrix<6>(x, w, y, output.w, num_input, epilogue, stream);
            if (output.h == 7)
                return launch_innerproduct_small_matrix<7>(x, w, y, output.w, num_input, epilogue, stream);
            return launch_innerproduct_small_matrix<8>(x, w, y, output.w, num_input, epilogue, stream);
        }
        else if (innerproduct_full_tiles(input, output, num_input))
        {
            const dim3 blocks_per_grid(output.w / 16, output.h / 16);
            const int threads_per_block = 64;
            innerproduct_tiled_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(x, w, y, output.w, num_input, epilogue, nullptr);
        }
        else
        {
            const dim3 block(16, 16);
            const int column_tiles = (output.w - 1) / 16 + 1;
            const int blocks = column_tiles * ((output.h - 1) / 16 + 1);
            innerproduct_matrix_kernel<<<blocks, block, 0, stream>>>(x, w, y, output.h, output.w, num_input, column_tiles, epilogue);
        }
        return innerproduct_check_launch();
    }

    template<typename W>
    static int launch_innerproduct_input(const CudaMat& input, CudaMat& output, const W* weights, const CudaMat& bias,
                                         int num_input, int activation_type, float param0, float param1, const Option& opt, cudaStream_t stream)
    {
        if (input.elemsize == 4u)
            return launch_innerproduct<float>(input, output, weights, bias, num_input, activation_type, param0, param1, opt, stream);
        if (input.elemsize == 2u && opt.use_bf16_storage)
            return launch_innerproduct<InnerProductStorage16<true>>(input, output, weights, bias, num_input, activation_type, param0, param1, opt, stream);
        if (input.elemsize == 2u && opt.use_fp16_storage && !opt.use_bf16_storage)
            return launch_innerproduct<InnerProductStorage16<false>>(input, output, weights, bias, num_input, activation_type, param0, param1, opt, stream);
        NCNN_LOGE("  *  CUDA InnerProduct forward failed  invalid input storage");
        return -1;
    }

    int innerproduct_cuda(const CudaMat& input, CudaMat& output, const CudaMat& weights, const CudaMat& bias,
                          InnerProductWeightStorage weight_storage, int num_input, int activation_type, float param0, float param1,
                          CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        // Upload and forward options may differ. Only the recorded upload
        // format determines how to read the persistent model buffer.
        if (weight_storage == InnerProductWeightStorage::BF16)
            return launch_innerproduct_input(input, output, static_cast<const InnerProductStorage16<true>*>(weights.gpu_data), bias,
                                             num_input, activation_type, param0, param1, opt, stream);
        if (weight_storage == InnerProductWeightStorage::FP16)
            return launch_innerproduct_input(input, output, static_cast<const InnerProductStorage16<false>*>(weights.gpu_data), bias,
                                             num_input, activation_type, param0, param1, opt, stream);
        return launch_innerproduct_input(input, output, static_cast<const float*>(weights.gpu_data), bias,
                                         num_input, activation_type, param0, param1, opt, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
