// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "power_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <stdint.h>

namespace ncnn {

    static __device__ __forceinline__ float apply_power(float x, float power, float scale, float shift)
    {
        // Keep the two FP32 roundings, especially when shift cancels x * scale.
        const float base = __fadd_rn(shift, __fmul_rn(x, scale));
        if (power == 2.f) return base * base;
        if (power == 1.f) return base;
        if (power == 0.f) return 1.f;
        if (power == 3.f) return base * base * base;
        if (power == -1.f) return 1.f / base;
        // powf(-0, 0.5) is +0. Negative nonzero bases stay outside the domain.
        if (power == 0.5f) return sqrtf(__fadd_rn(base, 0.f));
        return powf(base, power);
    }

    template<typename T, int lanes>
    struct alignas(sizeof(T) * lanes) PowerPack
    {
        T v[lanes];
    };

    template<typename T, bool bf16, int lanes>
    static __global__ void power_kernel(const PowerPack<T, lanes>* input_blob, PowerPack<T, lanes>* output_blob,
                                        int count, int plane, int src_step, int dst_step, float power, float scale, float shift)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        int src = i;
        int dst = i;
        if constexpr (lanes == 1)
        {
            const int q = i / plane;
            src += q * (src_step - plane);
            dst += q * (dst_step - plane);
        }

        PowerPack<T, lanes> pack = input_blob[src];
        #pragma unroll
        for (int j = 0; j < lanes; j++)
        {
            float x;
            if constexpr (sizeof(T) == 4)
                x = pack.v[j];
            else if constexpr (bf16)
                x = __uint_as_float((unsigned int)pack.v[j] << 16);
            else
                x = __half2float(__ushort_as_half(pack.v[j]));

            const float y = apply_power(x, power, scale, shift);
            if constexpr (sizeof(T) == 4)
                pack.v[j] = y;
            else if constexpr (bf16)
                pack.v[j] = (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
            else
                pack.v[j] = __half_as_ushort(__float2half_rn(y));
        }
        output_blob[dst] = pack;
    }

    static bool power_vector_layout(const CudaMat& m, int plane)
    {
        // Owned CudaMat buffers are aligned. External views can start at an offset.
        return (m.c == 1 || m.cstep == (size_t)plane) && (m.refcount || (uintptr_t)m.gpu_data % 16 == 0);
    }

    template<typename T, bool bf16>
    static void launch_power(const CudaMat& input_blob, CudaMat& output_blob, float power, float scale, float shift, cudaStream_t stream)
    {
        constexpr int lanes = 16 / sizeof(T);
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        const int total = plane * input_blob.c;
        const int threads_per_block = 128;
        if (total % lanes == 0 && power_vector_layout(input_blob, plane) && power_vector_layout(output_blob, plane))
        {
            using Pack = PowerPack<T, lanes>;
            const int count = total / lanes;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            power_kernel<T, bf16, lanes><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const Pack*>(input_blob.gpu_data), static_cast<Pack*>(output_blob.gpu_data),
                count, plane, 0, 0, power, scale, shift);
        }
        else
        {
            // Map only logical elements. Leave inter-channel gaps and adjoining views untouched.
            using Scalar = PowerPack<T, 1>;
            const int blocks_per_grid = 1 + (total - 1) / threads_per_block;
            power_kernel<T, bf16, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const Scalar*>(input_blob.gpu_data), static_cast<Scalar*>(output_blob.gpu_data),
                total, plane, (int)input_blob.cstep, (int)output_blob.cstep, power, scale, shift);
        }
    }

    int power_cuda(const CudaMat& input_blob, CudaMat& output_blob, float power, float scale, float shift, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Power %s failed  get_stream returned %d", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
            launch_power<float, false>(input_blob, output_blob, power, scale, shift, stream);
        else if (opt.use_bf16_storage)
            launch_power<unsigned short, true>(input_blob, output_blob, power, scale, shift, stream);
        else
            launch_power<unsigned short, false>(input_blob, output_blob, power, scale, shift, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Power %s failed  kernel launch failed  %s",
                      &input_blob == &output_blob ? "inplace" : "forward", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
