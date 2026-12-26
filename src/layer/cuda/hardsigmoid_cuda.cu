// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "hardsigmoid_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

    template<typename T, bool bf16>
    static __device__ __forceinline__ T hardsigmoid_apply(T value, float alpha, float beta, float lower, float upper)
    {
        float x;
        if constexpr (sizeof(T) == sizeof(float))
            x = value;
        else if constexpr (bf16)
            x = __uint_as_float((unsigned int)value << 16);
        else
            x = __half2float(__ushort_as_half(value));

        // Preserve the CPU comparison order, including zero and negative slopes.
        const float y = x < lower ? 0.f : x > upper ? 1.f : x * alpha + beta;
        if constexpr (sizeof(T) == sizeof(float))
            return y;
        else if constexpr (bf16)
            return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        else
            return __half_as_ushort(__float2half_rn(y));
    }

    template<typename T>
    struct alignas(16) HardSigmoidPack
    {
        T v[16 / sizeof(T)];
    };

    template<typename T, bool bf16>
    static __global__ void hardsigmoid_kernel(const HardSigmoidPack<T>* input, HardSigmoidPack<T>* output, int count,
                                             float alpha, float beta, float lower, float upper)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        HardSigmoidPack<T> pack = input[i];
        #pragma unroll
        for (int k = 0; k < (int)(16 / sizeof(T)); k++)
            pack.v[k] = hardsigmoid_apply<T, bf16>(pack.v[k], alpha, beta, lower, upper);
        output[i] = pack;
    }

    template<typename T, bool bf16>
    static __global__ void hardsigmoid_view_kernel(const T* input, T* output, int count, int plane,
                                                  size_t input_padding, size_t output_padding,
                                                  float alpha, float beta, float lower, float upper)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = input_padding || output_padding ? i / plane : 0;
        output[i + q * output_padding] = hardsigmoid_apply<T, bf16>(input[i + q * input_padding], alpha, beta, lower, upper);
    }

    template<typename T, bool bf16>
    static int hardsigmoid_launch(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, float lower, float upper, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        constexpr int lanes = 16 / sizeof(T);
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        const int count = plane * input_blob.c;

        // Only full, matching allocations own all alignment gaps, including the final one.
        const bool full = input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep;
        const bool dense_view = !full && (input_blob.c == 1 || (input_blob.cstep == plane && output_blob.cstep == plane))
                                && count % lanes == 0
                                && (input_blob.refcount || (uintptr_t)input_blob.gpu_data % 16 == 0)
                                && (output_blob.refcount || (uintptr_t)output_blob.gpu_data % 16 == 0);
        if (full || dense_view)
        {
            const int packs = (full ? input_blob.total() : count) / lanes;
            const int blocks_per_grid = 1 + (packs - 1) / threads_per_block;
            hardsigmoid_kernel<T, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const HardSigmoidPack<T>*>(input_blob.gpu_data), static_cast<HardSigmoidPack<T>*>(output_blob.gpu_data),
                packs, alpha, beta, lower, upper);
        }
        else
        {
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            const size_t input_padding = input_blob.c > 1 ? input_blob.cstep - plane : 0;
            const size_t output_padding = input_blob.c > 1 ? output_blob.cstep - plane : 0;
            hardsigmoid_view_kernel<T, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
                count, plane, input_padding, output_padding, alpha, beta, lower, upper);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid %s failed  kernel launch failed  %s",
                      input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int hardsigmoid_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, float lower, float upper, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid %s failed  get_stream returned %d", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
            return hardsigmoid_launch<float, false>(input_blob, output_blob, alpha, beta, lower, upper, stream);
        if (opt.use_bf16_storage)
            return hardsigmoid_launch<unsigned short, true>(input_blob, output_blob, alpha, beta, lower, upper, stream);
        return hardsigmoid_launch<unsigned short, false>(input_blob, output_blob, alpha, beta, lower, upper, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
