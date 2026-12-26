// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "log_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <stdint.h>

namespace ncnn {

    template<typename T, bool bf16>
    static __device__ __forceinline__ T log_apply(T value, float scale, float shift, float log_base_inv)
    {
        float x;
        if constexpr (sizeof(T) == sizeof(float))
            x = value;
        else if constexpr (bf16)
            x = __uint_as_float((unsigned int)value << 16);
        else
            x = __half2float(__ushort_as_half(value));

        // Keep the FP32 product rounded before adding a possibly cancelling shift.
        const float y = logf(shift + __fmul_rn(scale, x)) * log_base_inv;
        if constexpr (sizeof(T) == sizeof(float))
            return y;
        else if constexpr (bf16)
            return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        else
            return __half_as_ushort(__float2half_rn(y));
    }

    template<typename T>
    struct alignas(16) LogVector
    {
        T data[16 / sizeof(T)];
    };

    template<typename T, bool bf16, bool vectorized>
    static __global__ void log_kernel(const T* input, T* output, unsigned count, unsigned groups, unsigned plane,
                                      size_t input_cstep, size_t output_cstep, float scale, float shift, float log_base_inv)
    {
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        constexpr unsigned width = vectorized ? 16 / sizeof(T) : 1;
        const unsigned q = groups == count ? 0 : i / groups;
        const unsigned offset = (i - q * groups) * width;
        input += q * input_cstep + offset;
        output += q * output_cstep + offset;

        if constexpr (vectorized)
        {
            if (offset + width <= plane)
            {
                LogVector<T> values = *reinterpret_cast<const LogVector<T>*>(input);
                #pragma unroll
                for (unsigned j = 0; j < width; ++j)
                    values.data[j] = log_apply<T, bf16>(values.data[j], scale, shift, log_base_inv);
                *reinterpret_cast<LogVector<T>*>(output) = values;
                return;
            }
        }

        for (unsigned j = 0; j < width && offset + j < plane; ++j)
            output[j] = log_apply<T, bf16>(input[j], scale, shift, log_base_inv);
    }

    static bool log_vector_aligned(const CudaMat& blob)
    {
        return blob.refcount || (((uintptr_t)blob.gpu_data & 15u) == 0 && (blob.c == 1 || (blob.cstep * blob.elemsize & 15u) == 0));
    }

    template<typename T, bool bf16, bool vectorized>
    static void log_launch(const CudaMat& input_blob, CudaMat& output_blob, float scale, float shift, float log_base_inv, cudaStream_t stream)
    {
        constexpr unsigned width = vectorized ? 16 / sizeof(T) : 1;
        const unsigned plane = (unsigned)input_blob.w * input_blob.h * input_blob.d;
        const bool dense = input_blob.cstep == plane && output_blob.cstep == plane;
        const unsigned span = dense ? plane * input_blob.c : plane;
        const unsigned groups = (span + width - 1) / width;
        const unsigned count = dense ? groups : groups * input_blob.c;
        const unsigned threads_per_block = 256;
        const unsigned blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
        log_kernel<T, bf16, vectorized><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
            count, groups, span, input_blob.cstep, output_blob.cstep, scale, shift, log_base_inv);
    }

    template<bool vectorized>
    static int log_dispatch(const CudaMat& input_blob, CudaMat& output_blob, float scale, float shift, float log_base_inv, const char* path, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Log %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
            log_launch<float, false, vectorized>(input_blob, output_blob, scale, shift, log_base_inv, stream);
        else if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            log_launch<unsigned short, true, vectorized>(input_blob, output_blob, scale, shift, log_base_inv, stream);
        else if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            log_launch<unsigned short, false, vectorized>(input_blob, output_blob, scale, shift, log_base_inv, stream);
        else
        {
            NCNN_LOGE("  *  CUDA Log %s failed  expected FP32, FP16 or BF16 with matching storage options", path);
            return -1;
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Log %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int log_cuda(const CudaMat& input_blob, CudaMat& output_blob, float scale, float shift, float log_base_inv, CudaCompute& cmd, const Option& opt)
    {
        if (log_vector_aligned(input_blob) && log_vector_aligned(output_blob))
            return log_dispatch<true>(input_blob, output_blob, scale, shift, log_base_inv, "forward", cmd, opt);
        return log_dispatch<false>(input_blob, output_blob, scale, shift, log_base_inv, "forward", cmd, opt);
    }

    int log_cuda_inplace(CudaMat& input_blob, float scale, float shift, float log_base_inv, CudaCompute& cmd, const Option& opt)
    {
        if (log_vector_aligned(input_blob))
            return log_dispatch<true>(input_blob, input_blob, scale, shift, log_base_inv, "inplace", cmd, opt);
        return log_dispatch<false>(input_blob, input_blob, scale, shift, log_base_inv, "inplace", cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
