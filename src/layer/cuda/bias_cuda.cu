// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "bias_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ float bias_load(T x)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return __uint_as_float((unsigned int)x << 16);
        else
            return (float)x;
    }

    template<typename T>
    static __device__ __forceinline__ T bias_store(float x)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return (unsigned short)((__float_as_uint(x) + 0x8000u) >> 16);
        else
            return (T)x;
    }

    template<typename T>
    struct alignas(16) BiasVector
    {
        static constexpr int lanes = 16 / sizeof(T);
        T v[lanes];
    };

    template<typename T>
    static __global__ void bias_inplace_kernel(BiasVector<T>* data, const float* bias, int count, int vectors_per_channel)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const float offset = bias[i / vectors_per_channel];
        BiasVector<T> values = data[i];
        #pragma unroll
        for (int j = 0; j < BiasVector<T>::lanes; j++)
            values.v[j] = bias_store<T>(bias_load(values.v[j]) + offset);
        data[i] = values;
    }

    template<typename T>
    static __global__ void bias_view_kernel(T* data, const float* bias, int count, int plane, size_t cstep)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        T& x = data[q * cstep + (i - q * plane)];
        x = bias_store<T>(bias_load(x) + bias[q]);
    }

    template<typename T>
    static void bias_launch(CudaMat& input_blob, const float* bias, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        if (input_blob.refcount)
        {
            // The last aligned vector of each channel may include its padding.
            using Vector = BiasVector<T>;
            const int vectors_per_channel = (int)input_blob.cstep / Vector::lanes;
            const int count = input_blob.c * vectors_per_channel;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            bias_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<Vector*>(input_blob.gpu_data), bias, count, vectors_per_channel);
        }
        else
        {
            const int plane = input_blob.w * input_blob.h * input_blob.d;
            const int count = plane * input_blob.c;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            bias_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<T*>(input_blob.gpu_data), bias, count, plane, input_blob.cstep);
        }
    }

    int bias_cuda_inplace(CudaMat& input_blob, const CudaMat& bias_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  get_stream returned %d", ret);
            return ret;
        }

        const float* bias = static_cast<const float*>(bias_blob.gpu_data);
        if (input_blob.elemsize == sizeof(float))
            bias_launch<float>(input_blob, bias, stream);
        else if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            bias_launch<unsigned short>(input_blob, bias, stream);
        else if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            bias_launch<__half>(input_blob, bias, stream);
        else
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  expected FP32, FP16 or BF16 with matching storage options");
            return -1;
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
