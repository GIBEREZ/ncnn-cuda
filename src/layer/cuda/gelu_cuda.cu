// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gelu_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <limits.h>
#include <type_traits>

namespace ncnn {

    template<bool fast, bool bf16, bool half_math, typename T>
    static __device__ T gelu_activate(T value)
    {
        float x;
        if constexpr (sizeof(T) == 4)
            x = value;
        else if constexpr (bf16)
            x = __uint_as_float((unsigned int)value << 16);
        else
            x = __half2float(__ushort_as_half(value));

        // Keep the gate in FP32, including the negative tail of the exact GELU.
        float gate;
        if constexpr (fast)
            gate = 0.5f * (1.f + tanhf(0.79788452f * (x + 0.044715f * x * x * x)));
        else
            gate = 0.5f * erfcf(-0.70710678f * x);

        if constexpr (sizeof(T) == 4)
            return x * gate;
        else if constexpr (bf16)
            return (unsigned short)((__float_as_uint(x * gate) + 0x8000u) >> 16);
        else if constexpr (half_math)
            return __half_as_ushort(__hmul(__ushort_as_half(value), __float2half_rn(gate)));
        else
            return __half_as_ushort(__float2half_rn(x * gate));
    }

    template<bool fast, bool bf16, bool half_math, typename Vec>
    static __global__ void gelu_kernel(const Vec* input_blob, Vec* output_blob, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        Vec v = input_blob[i];
        v.x = gelu_activate<fast, bf16, half_math>(v.x);
        v.y = gelu_activate<fast, bf16, half_math>(v.y);
        v.z = gelu_activate<fast, bf16, half_math>(v.z);
        v.w = gelu_activate<fast, bf16, half_math>(v.w);
        output_blob[i] = v;
    }

    template<bool fast, bool bf16, bool half_math, typename T>
    static __global__ void gelu_view_kernel(const T* input_blob, T* output_blob, int count, int plane, size_t input_gap, size_t output_gap)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = input_gap || output_gap ? i / plane : 0;
        output_blob[i + q * output_gap] = gelu_activate<fast, bf16, half_math>(input_blob[i + q * input_gap]);
    }

    static bool gelu_view_fits(const CudaMat& blob, size_t plane)
    {
        const size_t capacity = blob.alloc_bytes / blob.elemsize;
        return capacity >= plane && (blob.c == 1 || (blob.cstep >= plane && blob.cstep <= (capacity - plane) / (blob.c - 1)));
    }

    template<bool fast, typename T, bool bf16 = false, bool half_math = false>
    static int gelu_launch(const CudaMat& input_blob, CudaMat& output_blob, const char* path, cudaStream_t stream)
    {
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        const size_t step = alignSize((size_t)plane * sizeof(T), 16) / sizeof(T);
        const size_t bytes = step * input_blob.c * sizeof(T);
        // Only matching full allocations own the padding after every channel.
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == step && output_blob.cstep == step
            && input_blob.alloc_bytes == bytes && output_blob.alloc_bytes == bytes)
        {
            using Vec = typename std::conditional<sizeof(T) == 4, float4, ushort4>::type;
            const int count = input_blob.total() / 4;
            const int threads_per_block = count <= 4096 ? 32 : 128;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            gelu_kernel<fast, bf16, half_math><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const Vec*>(input_blob.gpu_data), static_cast<Vec*>(output_blob.gpu_data), count);
        }
        else
        {
            // A borrowed view may start at a scalar offset and end before the last channel's padding.
            if (!gelu_view_fits(input_blob, plane) || !gelu_view_fits(output_blob, plane))
            {
                NCNN_LOGE("  *  CUDA GELU %s failed  invalid channel stride or insufficient storage", path);
                return -100;
            }
            const int count = plane * input_blob.c;
            const int threads_per_block = 128;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            gelu_view_kernel<fast, bf16, half_math><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data), count, plane,
                input_blob.c == 1 ? 0 : input_blob.cstep - plane, input_blob.c == 1 ? 0 : output_blob.cstep - plane);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA GELU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<bool fast>
    static int gelu_dispatch(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt, const char* path, cudaStream_t stream)
    {
        if (input_blob.elemsize == 4u)
            return gelu_launch<fast, float>(input_blob, output_blob, path, stream);
        if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            return gelu_launch<fast, unsigned short, true>(input_blob, output_blob, path, stream);
        if (input_blob.elemsize == 2u && opt.use_fp16_storage)
        {
            if (opt.use_fp16_arithmetic)
                return gelu_launch<fast, unsigned short, false, true>(input_blob, output_blob, path, stream);
            return gelu_launch<fast, unsigned short>(input_blob, output_blob, path, stream);
        }
        NCNN_LOGE("  *  CUDA GELU %s failed  unsupported storage type or options", path);
        return -100;
    }

    int gelu_cuda(const CudaMat& input_blob, CudaMat& output_blob, bool fast_gelu, CudaCompute& cmd, const Option& opt)
    {
        const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GELU %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.empty() || output_blob.empty() || !input_blob.gpu_data || !output_blob.gpu_data
            || input_blob.elemsize != output_blob.elemsize)
        {
            NCNN_LOGE("  *  CUDA GELU %s failed  invalid input or output layout", path);
            return -100;
        }
        // Full CudaMat allocations already bound the element count to INT_MAX.
        if ((!input_blob.refcount || !output_blob.refcount)
            && (input_blob.w <= 0 || input_blob.h <= 0 || input_blob.d <= 0 || input_blob.c <= 0
                || input_blob.w > INT_MAX / input_blob.h / input_blob.d / input_blob.c))
        {
            NCNN_LOGE("  *  CUDA GELU %s failed  invalid view dimensions", path);
            return -100;
        }
        return fast_gelu ? gelu_dispatch<true>(input_blob, output_blob, opt, path, stream)
                         : gelu_dispatch<false>(input_blob, output_blob, opt, path, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
