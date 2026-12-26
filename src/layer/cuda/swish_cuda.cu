// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swish_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <stdint.h>

namespace ncnn {

    static __device__ float activate(float x)
    {
        return __fdividef(x, 1.f + __expf(-x));
    }

    template<bool bf16, bool half_math>
    static __device__ unsigned short activate16(unsigned short bits)
    {
        const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        // Evaluate the nonlinear gate in FP32, including the negative tail.
        const float gate = __frcp_rn(1.f + __expf(-x));
        if (half_math)
            return __half_as_ushort(__hmul(__ushort_as_half(bits), __float2half_rn(gate)));
        const float y = x * gate;
        if (bf16)
            return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        return __half_as_ushort(__float2half_rn(y));
    }

    static __global__ void swish_fp32_kernel(const float4* input_blob, float4* output_blob, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const float4 v = input_blob[i];
        output_blob[i] = make_float4(activate(v.x), activate(v.y), activate(v.z), activate(v.w));
    }

    struct alignas(16) SwishPack8
    {
        unsigned short v[8];
    };

    template<bool bf16, bool half_math>
    static __global__ void swish_16_kernel(const SwishPack8* input_blob, SwishPack8* output_blob, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        SwishPack8 values = input_blob[i];
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            values.v[k] = activate16<bf16, half_math>(values.v[k]);
        output_blob[i] = values;
    }

    template<typename T, bool bf16, bool half_math>
    static __global__ void swish_view_kernel(const T* input_blob, T* output_blob, int count, int plane,
                                             size_t input_padding, size_t output_padding)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const int q = input_padding || output_padding ? i / plane : 0;
        const T x = input_blob[i + q * input_padding];
        if constexpr (sizeof(T) == sizeof(float))
            output_blob[i + q * output_padding] = activate(x);
        else
            output_blob[i + q * output_padding] = activate16<bf16, half_math>(x);
    }

    template<typename T, bool bf16 = false, bool half_math = false>
    static int swish_launch(const CudaMat& input_blob, CudaMat& output_blob, const char* path, cudaStream_t stream)
    {
        constexpr int lanes = 16 / sizeof(T);
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        // Only matching, owned tensors can safely include the channel padding.
        const bool owned = input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep;
        const int count = owned ? input_blob.total() : plane * input_blob.c;
        if (owned || ((input_blob.c == 1 || (input_blob.cstep == plane && output_blob.cstep == plane))
                      && count % lanes == 0 && (((uintptr_t)input_blob.gpu_data | (uintptr_t)output_blob.gpu_data) & 15u) == 0))
        {
            const int vectors = count / lanes;
            const int threads_per_block = sizeof(T) == sizeof(float) ? (vectors <= 32 ? 32 : 256) : 128;
            const int blocks_per_grid = (vectors + threads_per_block - 1) / threads_per_block;
            if constexpr (sizeof(T) == sizeof(float))
                swish_fp32_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    static_cast<const float4*>(input_blob.gpu_data), static_cast<float4*>(output_blob.gpu_data), vectors);
            else
                swish_16_kernel<bf16, half_math><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    static_cast<const SwishPack8*>(input_blob.gpu_data), static_cast<SwishPack8*>(output_blob.gpu_data), vectors);
        }
        else
        {
            // External views may end directly after the last valid element.
            const int threads_per_block = 256;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            swish_view_kernel<T, bf16, half_math><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data), count, plane,
                input_blob.cstep - plane, output_blob.cstep - plane);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Swish %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int swish_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Swish %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.empty() || !input_blob.gpu_data || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Swish %s failed  missing input or output device storage", path);
            return -100;
        }
        if (input_blob.elemsize == 4u)
            return swish_launch<float>(input_blob, output_blob, path, stream);
        if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            return swish_launch<unsigned short, true>(input_blob, output_blob, path, stream);
        if (input_blob.elemsize == 2u && opt.use_fp16_storage)
        {
            if (opt.use_fp16_arithmetic)
                return swish_launch<unsigned short, false, true>(input_blob, output_blob, path, stream);
            return swish_launch<unsigned short>(input_blob, output_blob, path, stream);
        }

        NCNN_LOGE("  *  CUDA Swish %s failed  expected FP32, FP16 or BF16 input with matching storage options", path);
        return -100;
    }

} // namespace ncnn
#endif // NCNN_CUDA
