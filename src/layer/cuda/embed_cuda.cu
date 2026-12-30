// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "embed_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ float embed_load(T x)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return __uint_as_float((unsigned int)x << 16);
        else
            return (float)x;
    }

    template<typename T>
    static __device__ __forceinline__ T embed_store(float x)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return (unsigned short)((__float_as_uint(x) + 0x8000u) >> 16);
        else
            return (T)x;
    }

    template<typename T, int lanes>
    struct alignas(lanes * sizeof(T)) EmbedVector
    {
        T v[lanes];
    };

    template<typename T, typename Out, int lanes>
    static __global__ void embed_kernel(const int* indices, Out* output, const T* weights, const float* bias,
                                        int input_dim, int width, int count, float weight_scale)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int row = i / width;
        const int col = i - row * width;
        const int word = min(max(indices[row], 0), input_dim - 1);
        using Input = EmbedVector<T, lanes>;
        using Output = EmbedVector<Out, lanes>;
        const Input values = reinterpret_cast<const Input*>(weights)[word * width + col];
        Output result;
        #pragma unroll
        for (int j = 0; j < lanes; j++)
        {
            if constexpr (std::is_same<T, Out>::value)
                result.v[j] = bias ? embed_store<Out>(embed_load(values.v[j]) + bias[col * lanes + j]) : values.v[j];
            else
            {
                const float scaled = __fmul_rn((float)values.v[j], __fdiv_rn(1.f, weight_scale));
                result.v[j] = bias ? scaled + bias[col * lanes + j] : scaled;
            }
        }
        reinterpret_cast<Output*>(output)[i] = result;
    }

    template<typename T, typename Out = T>
    static void embed_launch(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weights,
                             const CudaMat& bias, int input_dim, float weight_scale, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        const int* indices = static_cast<const int*>(input_blob.gpu_data);
        const T* table = static_cast<const T*>(weights.gpu_data);
        Out* output = static_cast<Out*>(output_blob.gpu_data);
        const float* offsets = static_cast<const float*>(bias.gpu_data);
        const int width = output_blob.w;
        const int count = width * output_blob.h;
        // The table, FP32 bias and output must all start each row on a
        // four-element boundary. Retain scalar lanes for short rows.
        if (width >= 32 && width % 4 == 0)
        {
            const int blocks_per_grid = (count / 4 - 1) / threads_per_block + 1;
            embed_kernel<T, Out, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                indices, output, table, offsets, input_dim, width / 4, count / 4, weight_scale);
        }
        else
        {
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            embed_kernel<T, Out, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                indices, output, table, offsets, input_dim, width, count, weight_scale);
        }
    }

#if NCNN_WEIGHT_QUANT
    // Each eight-lane group covers a full 32-code block. Four adjacent
    // codes always share the same multiplier and one aligned FP32 store.
    static __global__ void embed_q8_0_kernel(const int* indices, float* output, const signed char* weights, const float* bias,
                                             const __half* descales, int input_dim, int width, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int row = i / width;
        const int col = i - row * width;
        const int word = min(max(indices[row], 0), input_dim - 1);
        const int offset = word * width + col;
        const float scale = __half2float(descales[offset / 8]);
        const auto codes = reinterpret_cast<const EmbedVector<signed char, 4>*>(weights)[offset];
        EmbedVector<float, 4> result;
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const float value = __fmul_rn((float)codes.v[j], scale);
            result.v[j] = bias ? value + bias[col * 4 + j] : value;
        }
        reinterpret_cast<EmbedVector<float, 4>*>(output)[i] = result;
    }
#endif

    int embed_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weights,
                   const CudaMat& bias, const CudaMat& descales, int input_dim, float weight_scale, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Embed forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        if (weights.elemsize == sizeof(float))
            embed_launch<float>(input_blob, output_blob, weights, bias, input_dim, weight_scale, stream);
#if NCNN_WEIGHT_QUANT
        else if (!descales.empty())
        {
            const int count = output_blob.w / 4 * output_blob.h;
            const int threads_per_block = 128;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            embed_q8_0_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const int*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data),
                static_cast<const signed char*>(weights.gpu_data), static_cast<const float*>(bias.gpu_data),
                static_cast<const __half*>(descales.gpu_data), input_dim, output_blob.w / 4, count);
        }
#endif
#if NCNN_INT8
        else if (weights.elemsize == 1u)
            embed_launch<signed char, float>(input_blob, output_blob, weights, bias, input_dim, weight_scale, stream);
#endif
        else if (opt.use_bf16_storage)
            embed_launch<unsigned short>(input_blob, output_blob, weights, bias, input_dim, weight_scale, stream);
        else
            embed_launch<__half>(input_blob, output_blob, weights, bias, input_dim, weight_scale, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Embed forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
