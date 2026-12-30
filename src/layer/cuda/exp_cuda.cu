// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "exp_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ T exp_value(T value, float base, float scale, float shift)
    {
        constexpr bool bf16 = std::is_same<T, unsigned short>::value;
        float x;
        if constexpr (bf16)
            x = __uint_as_float((unsigned int)value << 16);
        else
            x = (float)value;

        const float exponent = scale * x + shift;
        const float y = base == -1.f ? __expf(exponent) : powf(base, exponent);
        if constexpr (bf16)
            return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        else
            return (T)y;
    }

    template<typename T>
    struct alignas(16) ExpVector
    {
        static constexpr int lanes = 16 / sizeof(T);
        T v[lanes];
    };

    template<typename T>
    static __global__ void exp_kernel(const ExpVector<T>* input, ExpVector<T>* output, int count, float base, float scale, float shift)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        ExpVector<T> values = input[i];
        #pragma unroll
        for (int j = 0; j < ExpVector<T>::lanes; j++)
            values.v[j] = exp_value(values.v[j], base, scale, shift);
        output[i] = values;
    }

    template<typename T>
    static __global__ void exp_view_kernel(const T* input, T* output, int count, int plane, size_t input_step, size_t output_step, float base, float scale, float shift)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        const int j = i - q * plane;
        output[q * output_step + j] = exp_value(input[q * input_step + j], base, scale, shift);
    }

    template<typename T>
    static void exp_launch(const CudaMat& input_blob, CudaMat& output_blob, float base, float scale, float shift, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep)
        {
            using Vector = ExpVector<T>;
            const int count = input_blob.total() / Vector::lanes;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            exp_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const Vector*>(input_blob.gpu_data), static_cast<Vector*>(output_blob.gpu_data), count, base, scale, shift);
        }
        else
        {
            const int plane = input_blob.w * input_blob.h * input_blob.d;
            const int count = plane * input_blob.c;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            exp_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
                count, plane, input_blob.cstep, output_blob.cstep, base, scale, shift);
        }
    }

    static int exp_dispatch(const CudaMat& input_blob, CudaMat& output_blob, float base, float scale, float shift, const char* path, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Exp %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
            exp_launch<float>(input_blob, output_blob, base, scale, shift, stream);
        else if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            exp_launch<unsigned short>(input_blob, output_blob, base, scale, shift, stream);
        else if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            exp_launch<__half>(input_blob, output_blob, base, scale, shift, stream);
        else
        {
            NCNN_LOGE("  *  CUDA Exp %s failed  expected FP32, FP16 or BF16 with matching storage options", path);
            return -1;
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Exp %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int exp_cuda(const CudaMat& input_blob, CudaMat& output_blob, float base, float scale, float shift, CudaCompute& cmd, const Option& opt)
    {
        return exp_dispatch(input_blob, output_blob, base, scale, shift, "forward", cmd, opt);
    }

    int exp_cuda_inplace(CudaMat& input_blob, float base, float scale, float shift, CudaCompute& cmd, const Option& opt)
    {
        return exp_dispatch(input_blob, input_blob, base, scale, shift, "inplace", cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
