// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "relu_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>

namespace ncnn {

    template<bool leaky, bool bf16, typename T>
    static __device__ T relu_value(T x, float slope)
    {
        if constexpr (std::is_same<T, float>::value)
        {
            return x < 0.f ? (leaky ? x * slope : 0.f) : x;
        }
        else if constexpr (std::is_same<T, signed char>::value)
        {
            return x < 0 ? 0 : x;
        }
        else
        {
            if constexpr (!leaky)
                return x > 0x8000u ? 0 : x;

            // Both 16-bit storage formats use FP32 for the leaky product.
            const float v = bf16 ? __uint_as_float((unsigned int)x << 16) : __half2float(__ushort_as_half(x));
            const float y = v < 0.f ? v * slope : v;
            return bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(y));
        }
    }

    template<bool leaky, bool bf16>
    static __device__ unsigned int relu_pair(unsigned int bits, float slope)
    {
        // Each unsigned 16-bit lane above the encoding of -0 is negative.
        if constexpr (!leaky)
            return bits & __vcmpleu2(bits, 0x80008000u);

        const unsigned int lo = relu_value<true, bf16>((unsigned short)bits, slope);
        const unsigned int hi = relu_value<true, bf16>((unsigned short)(bits >> 16), slope);
        return lo | (hi << 16);
    }

    template<bool leaky, bool bf16, typename V>
    static __global__ void relu_kernel(const V* input_blob, V* output_blob, int count, float slope)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const V v = input_blob[i];
        if constexpr (std::is_same<V, float4>::value)
        {
            output_blob[i] = make_float4(relu_value<leaky, bf16>(v.x, slope), relu_value<leaky, bf16>(v.y, slope),
                                         relu_value<leaky, bf16>(v.z, slope), relu_value<leaky, bf16>(v.w, slope));
        }
        else if constexpr (std::is_same<V, int4>::value)
        {
            output_blob[i] = make_int4(__vmaxs4(v.x, 0), __vmaxs4(v.y, 0), __vmaxs4(v.z, 0), __vmaxs4(v.w, 0));
        }
        else
        {
            output_blob[i] = make_uint4(relu_pair<leaky, bf16>(v.x, slope), relu_pair<leaky, bf16>(v.y, slope),
                                        relu_pair<leaky, bf16>(v.z, slope), relu_pair<leaky, bf16>(v.w, slope));
        }
    }

    template<bool leaky, bool bf16, typename T>
    static __global__ void relu_view_kernel(const T* input_blob, T* output_blob, int count, int channel_size,
                                            size_t input_step, size_t output_step, float slope)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / channel_size;
        const int j = i - q * channel_size;
        output_blob[q * output_step + j] = relu_value<leaky, bf16>(input_blob[q * input_step + j], slope);
    }

    template<typename T, bool leaky, bool bf16 = false>
    static int relu_launch(const CudaMat& input_blob, CudaMat& output_blob, int number, float slope, cudaStream_t stream)
    {
        using V = std::conditional_t<std::is_same<T, float>::value, float4,
                                     std::conditional_t<std::is_same<T, signed char>::value, int4, uint4>>;
        constexpr int lanes = sizeof(V) / sizeof(T);
        const int channel_size = input_blob.w * input_blob.h * input_blob.d;

        // Only matching, owned tensors may include channel padding in a vector.
        // A dense view can use the same kernel if its entire extent is aligned.
        const bool owned = input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep;
        if (owned || (input_blob.cstep == channel_size && output_blob.cstep == channel_size && number % lanes == 0
                      && ((uintptr_t)input_blob.gpu_data | (uintptr_t)output_blob.gpu_data) % alignof(V) == 0))
        {
            const int count = number / lanes;
            const int threads_per_block = count <= 8192 ? 64 : 128;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            relu_kernel<leaky, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const V*>(input_blob.gpu_data), static_cast<V*>(output_blob.gpu_data), count, slope);
        }
        else
        {
            const int count = channel_size * input_blob.c;
            const int threads_per_block = 128;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            relu_view_kernel<leaky, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data), count, channel_size,
                input_blob.cstep, output_blob.cstep, slope);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ReLU %s failed  kernel launch failed  %s", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int relu_cuda(const CudaMat& input_blob, CudaMat& output_blob, int number, float slope, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ReLU %s failed  get_stream returned %d", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
        {
            if (slope == 0.f)
                return relu_launch<float, false>(input_blob, output_blob, number, slope, stream);
            return relu_launch<float, true>(input_blob, output_blob, number, slope, stream);
        }

        if (input_blob.elemsize == 1u)
        {
            if (output_blob.elemsize != 1u || slope != 0.f || !opt.use_int8_storage)
            {
                NCNN_LOGE("  *  CUDA ReLU %s failed  INT8 requires matching byte storage and zero slope", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
                return -1;
            }
            return relu_launch<signed char, false>(input_blob, output_blob, number, slope, stream);
        }

        if (input_blob.elemsize != 2u || output_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
        {
            NCNN_LOGE("  *  CUDA ReLU %s failed  expected FP16 or BF16 tensors with matching storage options", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
            return -1;
        }

        if (slope == 0.f)
            return relu_launch<unsigned short, false>(input_blob, output_blob, number, slope, stream);
        if (opt.use_bf16_storage)
            return relu_launch<unsigned short, true, true>(input_blob, output_blob, number, slope, stream);
        return relu_launch<unsigned short, true>(input_blob, output_blob, number, slope, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
