// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "innerproduct_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cuda_runtime.h>
#include <stdint.h>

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

    // Each block owns one output and streams one contiguous row of weights.
    // Pooling's 1x1 channels may have padding even when their weights are dense.
    template<bool vectorized, bool stream_weights = false, typename T>
    static __global__ void innerproduct_vector_kernel(const T* input, const float* weights, T* output, int k,
                                               int spatial, int cstep, InnerProductEpilogue epilogue)
    {
        const int col = blockIdx.x;
        const int lane = threadIdx.x;
        weights += (size_t)col * k;
        float sum = 0.f;

        if (vectorized)
        {
            const float4* row = reinterpret_cast<const float4*>(weights);
            // Stream long, single-use filters while keeping the input hot.
            #pragma unroll 4
            for (int i = lane; i < k / 4; i += blockDim.x)
            {
                const float4 w = stream_weights ? __ldcs(row + i) : row[i];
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
                sum += x.x * w.x;
                sum += x.y * w.y;
                sum += x.z * w.z;
                sum += x.w * w.w;
            }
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
                sum += input[pos] * weights[i];
                pos += stride;
                offset += remainder;
                if (offset >= spatial)
                {
                    offset -= spatial;
                    pos += cstep - spatial;
                }
            }
        }

        for (int shift = 16; shift > 0; shift >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, shift);

        __shared__ float partial[32];
        if (lane % 32 == 0)
            partial[lane / 32] = sum;
        __syncthreads();
        if (lane < 32)
        {
            sum = lane < blockDim.x / 32 ? partial[lane] : 0.f;
            for (int shift = 16; shift > 0; shift >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, shift);
            if (lane == 0)
                output[col] = epilogue.apply(sum, col);
        }
    }

    // For 2-8 dense rows, each block reuses one filter across all input rows.
    template<int rows, bool vectorized, typename T>
    static __global__ void innerproduct_small_matrix_kernel(const T* __restrict__ input, const float* __restrict__ weights,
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
                const float4 w = reinterpret_cast<const float4*>(weights)[i];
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

    template<int rows, typename T>
    static int launch_innerproduct_small_matrix(const T* input, const float* weights, T* output, int n, int k, InnerProductEpilogue epilogue, cudaStream_t stream)
    {
        // The final reduction assigns one warp to each input row.
        const int threads_per_block = rows <= 4 && k < 8192 ? 128 : 256;
        const int blocks_per_grid = n;
        if (k % 4 == 0 && (uintptr_t)input % alignof(InnerProductInput4<T>) == 0 && (uintptr_t)weights % alignof(float4) == 0)
            innerproduct_small_matrix_kernel<rows, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, weights, output, n, k, epilogue);
        else
            innerproduct_small_matrix_kernel<rows, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, weights, output, n, k, epilogue);
        return innerproduct_check_launch();
    }

    // Matrix inputs reuse each tile of weights across 16 input rows.
    template<typename T>
    static __global__ void innerproduct_matrix_kernel(const T* input, const float* weights, T* output,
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

    static int innerproduct_cuda_pack_input(const CudaMat& input, CudaMat& packed, float scale, cudaStream_t stream)
    {
        const int spatial = input.w * input.h * input.d;
        const int cstep = input.c == 1 ? spatial : (int)input.cstep;
        const int blocks = (packed.w - 1) / 256 + 1;
        signed char* dst = static_cast<signed char*>(packed.gpu_data);
        if (input.elemsize == 1u)
            innerproduct_pack_input_kernel<<<blocks, 256, 0, stream>>>(static_cast<const signed char*>(input.gpu_data), dst, packed.w, spatial, cstep, scale);
        else
            innerproduct_pack_input_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(input.gpu_data), dst, packed.w, spatial, cstep, scale);
        return innerproduct_check_launch();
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
        int sum = 0;
#if __CUDA_ARCH__ >= 610
        if (packed_dot)
        {
            for (int i = lane; i < k / 16; i += blockDim.x)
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
        {
            for (int i = lane; i < k; i += blockDim.x)
                sum += (int)input[i] * weights[i];
        }
        for (int shift = 16; shift > 0; shift >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, shift);

        __shared__ int partial[8];
        if (lane % 32 == 0)
            partial[lane / 32] = sum;
        __syncthreads();
        if (lane < 32)
        {
            sum = lane < blockDim.x / 32 ? partial[lane] : 0;
            for (int shift = 16; shift > 0; shift >>= 1)
                sum += __shfl_down_sync(0xffffffff, sum, shift);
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
            const int ret = innerproduct_cuda_pack_input(input, packed, input_scale, stream);
            if (ret != 0)
                return ret;
            x = static_cast<const signed char*>(packed.gpu_data);
        }
        const bool packed_dot = opt.use_int8_arithmetic && opt.use_int8_storage;
        const signed char* w = static_cast<const signed char*>(weights.gpu_data);
        float* y = static_cast<float*>(output.gpu_data);
        const float* scales = static_cast<const float*>(descales.gpu_data);
        const InnerProductEpilogue epilogue = {static_cast<const float*>(bias.gpu_data), activation_type, param0, param1};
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

    template<typename T>
    static int launch_innerproduct(const CudaMat& input, CudaMat& output, const CudaMat& weights, const CudaMat& bias,
                          int num_input, int activation_type, float param0, float param1, const Option& opt, cudaStream_t stream)
    {
        const T* x = static_cast<const T*>(input.gpu_data);
        const float* w = static_cast<const float*>(weights.gpu_data);
        T* y = static_cast<T*>(output.gpu_data);
        const InnerProductEpilogue epilogue = {static_cast<const float*>(bias.gpu_data), activation_type, param0, param1};
        if (output.h == 1)
        {
            const int spatial = input.w * input.h * input.d;
            const int cstep = input.c == 1 ? spatial : (int)input.cstep;
            const int threads_per_block = num_input <= 512 ? 128 : 256;
            // Amortize the extra launch over large weight matrices. Keep the
            // direct strided kernel when no stream-ordered pool is available.
            if (opt.workspace_cudaallocator && spatial > 1 && cstep > spatial && num_input % 4 == 0 &&
                output.w >= 128 && (size_t)output.w * num_input >= 4 * 1024 * 1024)
            {
                CudaMat compact;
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
                innerproduct_vector_kernel<true, true><<<output.w, threads_per_block, 0, stream>>>(dense, w, y, num_input, num_input, num_input, epilogue);
                return innerproduct_check_launch();
            }
            if (num_input % 4 == 0 && spatial == cstep && num_input >= 4096 && (size_t)output.w * num_input >= 4 * 1024 * 1024)
                innerproduct_vector_kernel<true, true><<<output.w, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
            else if (num_input % 4 == 0 && (spatial == cstep || spatial == 1))
                innerproduct_vector_kernel<true><<<output.w, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
            else
                innerproduct_vector_kernel<false><<<output.w, threads_per_block, 0, stream>>>(x, w, y, num_input, spatial, cstep, epilogue);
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
        else
        {
            const dim3 block(16, 16);
            const int column_tiles = (output.w - 1) / 16 + 1;
            const int blocks = column_tiles * ((output.h - 1) / 16 + 1);
            innerproduct_matrix_kernel<<<blocks, block, 0, stream>>>(x, w, y, output.h, output.w, num_input, column_tiles, epilogue);
        }
        return innerproduct_check_launch();
    }

    int innerproduct_cuda(const CudaMat& input, CudaMat& output, const CudaMat& weights, const CudaMat& bias,
                          int num_input, int activation_type, float param0, float param1, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        if (input.elemsize == 4u)
            return launch_innerproduct<float>(input, output, weights, bias, num_input, activation_type, param0, param1, opt, stream);
        if (input.elemsize == 2u && opt.use_bf16_storage)
            return launch_innerproduct<InnerProductStorage16<true>>(input, output, weights, bias, num_input, activation_type, param0, param1, opt, stream);
        if (input.elemsize == 2u && opt.use_fp16_storage && !opt.use_bf16_storage)
            return launch_innerproduct<InnerProductStorage16<false>>(input, output, weights, bias, num_input, activation_type, param0, param1, opt, stream);
        NCNN_LOGE("  *  CUDA InnerProduct forward failed  invalid input storage");
        return -1;
    }
} // namespace ncnn

#endif // NCNN_CUDA
