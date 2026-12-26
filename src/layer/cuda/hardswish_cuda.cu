// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "hardswish_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <limits.h>
#include <stdint.h>

namespace ncnn {

    struct HardSwishParams
    {
        float alpha, beta, lower, upper;
    };

    template<typename T, bool bf16>
    static __device__ __forceinline__ T hardswish_apply(T value, const HardSwishParams& p)
    {
        float x;
        if constexpr (sizeof(T) == sizeof(float))
            x = value;
        else if constexpr (bf16)
            x = __uint_as_float((unsigned int)value << 16);
        else
            x = __half2float(__ushort_as_half(value));

        // Keep the CPU comparison order, including when alpha is nonpositive.
        const float y = x < p.lower ? 0.f : x > p.upper ? x : x * (x * p.alpha + p.beta);
        if constexpr (sizeof(T) == sizeof(float))
            return y;
        else if constexpr (bf16)
            return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        else
            return __half_as_ushort(__float2half_rn(y));
    }

    template<typename T>
    struct alignas(16) HardSwishPack
    {
        static constexpr int lanes = 16 / sizeof(T);
        T values[lanes];
    };

    template<typename T, bool bf16>
    static __global__ void hardswish_kernel(const HardSwishPack<T>* input_blob, HardSwishPack<T>* output_blob,
                                            int count, HardSwishParams params)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        HardSwishPack<T> v = input_blob[i];
#pragma unroll
        for (int j = 0; j < HardSwishPack<T>::lanes; ++j)
            v.values[j] = hardswish_apply<T, bf16>(v.values[j], params);
        output_blob[i] = v;
    }

    template<typename T, bool bf16>
    static __global__ void hardswish_view_kernel(const T* input_blob, T* output_blob, int count, int channel_size,
                                                 size_t input_padding, size_t output_padding, HardSwishParams params)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / channel_size;
        const T x = input_blob[i + q * input_padding];
        output_blob[i + q * output_padding] = hardswish_apply<T, bf16>(x, params);
    }

    static bool hardswish_valid_view(const CudaMat& blob, size_t channel_size)
    {
        const size_t capacity = blob.alloc_bytes / blob.elemsize;
        return blob.cstep >= channel_size && capacity >= channel_size
               && (blob.c == 1 || blob.cstep <= (capacity - channel_size) / (blob.c - 1))
               && (blob.refcount || (uintptr_t)blob.gpu_data % blob.elemsize == 0);
    }

    template<typename T, bool bf16>
    static int hardswish_launch(const CudaMat& input_blob, CudaMat& output_blob, HardSwishParams params, const char* path, cudaStream_t stream)
    {
        const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
        const size_t step = alignSize(channel_size * sizeof(T), 16) / sizeof(T);
        const size_t bytes = step * input_blob.c * sizeof(T);
        // Only complete tensors with identical channel layout own all the padding.
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == step && output_blob.cstep == step
            && input_blob.alloc_bytes == bytes && output_blob.alloc_bytes == bytes)
        {
            const int count = (int)(bytes / 16);
            const int threads_per_block = count <= 32 ? 32 : 128;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            hardswish_kernel<T, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const HardSwishPack<T>*>(input_blob.gpu_data), static_cast<HardSwishPack<T>*>(output_blob.gpu_data), count, params);
        }
        else
        {
            // A view can end immediately after the last valid element of its last channel.
            if (channel_size > (size_t)INT_MAX / input_blob.c || !hardswish_valid_view(input_blob, channel_size)
                || !hardswish_valid_view(output_blob, channel_size))
            {
                NCNN_LOGE("  *  CUDA HardSwish %s failed  invalid tensor stride, alignment or capacity", path);
                return -1;
            }

            const int count = (int)(channel_size * input_blob.c);
            const int threads_per_block = 256;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            hardswish_view_kernel<T, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data), count, (int)channel_size,
                input_blob.cstep - channel_size, output_blob.cstep - channel_size, params);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA HardSwish %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    static int hardswish_dispatch(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, const char* path, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSwish %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        const float lower = -beta / alpha;
        const HardSwishParams params = {alpha, beta, lower, 1.f / alpha + lower};
        if (input_blob.elemsize == 4u && output_blob.elemsize == 4u)
            return hardswish_launch<float, false>(input_blob, output_blob, params, path, stream);
        if (input_blob.elemsize == 2u && output_blob.elemsize == 2u)
        {
            if (opt.use_bf16_storage)
                return hardswish_launch<unsigned short, true>(input_blob, output_blob, params, path, stream);
            if (opt.use_fp16_storage)
                return hardswish_launch<unsigned short, false>(input_blob, output_blob, params, path, stream);
        }

        NCNN_LOGE("  *  CUDA HardSwish %s failed  expected FP32, FP16 or BF16 tensors with matching storage options", path);
        return -1;
    }

    int hardswish_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, CudaCompute& cmd, const Option& opt)
    {
        return hardswish_dispatch(input_blob, output_blob, alpha, beta, "forward", cmd, opt);
    }

    int hardswish_cuda_inplace(CudaMat& input_blob, float alpha, float beta, CudaCompute& cmd, const Option& opt)
    {
        return hardswish_dispatch(input_blob, input_blob, alpha, beta, "inplace", cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
