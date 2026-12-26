// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// Mish CUDA kernel: y = x * tanh(softplus(x)), softplus(x) = ln(1 + exp(x))

#include "mish_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    static __device__ __forceinline__ float mish_activation(float x)
    {
        // tanh(log(u)) = (u^2 - 1) / (u^2 + 1). Preserve the rounding of
        // 1 + exp(x) and the separate negative tail of the CPU softplus.
        // The gate rounds to 1 in FP32 above 10. Bound the exponential
        // before squaring so large positive inputs cannot overflow.
        const float e = __expf(fminf(x, 10.f));
        const float u = 1.f + e;
        const float gate = __fdividef(fmaf(u, u, -1.f), fmaf(u, u, 1.f));
        return x > 10.f ? x : x * (x < -20.f ? e : gate);
    }

    template<bool bf16, typename T>
    static __device__ __forceinline__ T mish_value(T value)
    {
        if constexpr (sizeof(T) == sizeof(float))
            return mish_activation(value);
        else if constexpr (bf16)
        {
            const float x = __uint_as_float((unsigned int)value << 16);
            return (unsigned short)((__float_as_uint(mish_activation(x)) + 0x8000u) >> 16);
        }
        else
        {
            const float x = __half2float(__ushort_as_half(value));
            return __half_as_ushort(__float2half_rn(mish_activation(x)));
        }
    }

    template<typename T>
    struct __align__(16) MishPack
    {
        T values[16 / sizeof(T)];
    };

    template<typename T, bool bf16>
    static __global__ void mish_kernel(const MishPack<T>* input, MishPack<T>* output, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        MishPack<T> v = input[i];
        #pragma unroll
        for (int k = 0; k < 16 / sizeof(T); k++)
            v.values[k] = mish_value<bf16>(v.values[k]);
        output[i] = v;
    }

    template<typename T, bool bf16>
    static __global__ void mish_strided_kernel(const T* input, T* output, int count, int channel_size,
                                                size_t input_cstep, size_t output_cstep)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / channel_size;
        const int offset = i - q * channel_size;
        output[q * output_cstep + offset] = mish_value<bf16>(input[q * input_cstep + offset]);
    }

    template<typename T, bool bf16>
    static int mish_launch(const CudaMat& input_blob, CudaMat& output_blob, const char* path, cudaStream_t stream)
    {
        const int channel_size = input_blob.w * input_blob.h * input_blob.d;
        // Only full CudaMat allocations own their aligned channel padding.
        // For very short channels, avoid computing more padding than data.
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep
            && input_blob.cstep <= 2u * (size_t)channel_size)
        {
            const int count = input_blob.total() / (16 / sizeof(T));
            const int threads_per_block = 128;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            mish_kernel<T, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const MishPack<T>*>(input_blob.gpu_data), static_cast<MishPack<T>*>(output_blob.gpu_data), count);
        }
        else
        {
            const int count = channel_size * input_blob.c;
            const int threads_per_block = 256;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            mish_strided_kernel<T, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
                count, channel_size, input_blob.cstep, output_blob.cstep);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Mish %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    static int mish_dispatch(const CudaMat& input_blob, CudaMat& output_blob, const char* path, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Mish %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.elemsize == 4u && output_blob.elemsize == 4u)
            return mish_launch<float, false>(input_blob, output_blob, path, stream);
        if (input_blob.elemsize == 2u && output_blob.elemsize == 2u)
        {
            if (opt.use_bf16_storage)
                return mish_launch<unsigned short, true>(input_blob, output_blob, path, stream);
            if (opt.use_fp16_storage)
                return mish_launch<unsigned short, false>(input_blob, output_blob, path, stream);
        }

        NCNN_LOGE("  *  CUDA Mish %s failed  expected FP32, FP16 or BF16 tensors with matching storage options", path);
        return -1;
    }

    int mish_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        return mish_dispatch(input_blob, output_blob, "forward", cmd, opt);
    }

    int mish_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt)
    {
        return mish_dispatch(input_blob, input_blob, "inplace", cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
