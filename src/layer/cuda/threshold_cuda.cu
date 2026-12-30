// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "threshold_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ float threshold_read(T value)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return __uint_as_float((unsigned int)value << 16);
        else
            return (float)value;
    }

    template<typename T>
    static __device__ __forceinline__ T threshold_write(float value)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
        else
            return (T)value;
    }

    template<typename T>
    struct alignas(16) ThresholdPacket
    {
        T values[16 / sizeof(T)];
    };

    template<typename T>
    static __global__ void threshold_kernel(const ThresholdPacket<T>* src, ThresholdPacket<T>* dst, size_t count, float threshold)
    {
        const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        ThresholdPacket<T> packet = src[i];
        #pragma unroll
        for (int k = 0; k < 16 / sizeof(T); ++k)
            packet.values[k] = threshold_write<T>(threshold_read(packet.values[k]) > threshold ? 1.f : 0.f);
        dst[i] = packet;
    }

    template<typename T>
    static __global__ void threshold_view_kernel(const T* src, T* dst, size_t count, int plane, size_t in_step, size_t out_step, float threshold)
    {
        const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const size_t q = i / plane;
        const size_t p = i - q * plane;
        dst[q * out_step + p] = threshold_write<T>(threshold_read(src[q * in_step + p]) > threshold ? 1.f : 0.f);
    }

    template<typename T>
    static void threshold_launch(const CudaMat& input_blob, CudaMat& output_blob, float threshold, cudaStream_t stream)
    {
        const unsigned int threads_per_block = 128;
        // A full owned tensor may include padding. An offset view must not write outside its valid range.
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep)
        {
            const size_t count = input_blob.total() / (16 / sizeof(T));
            const unsigned int blocks_per_grid = (unsigned int)((count + threads_per_block - 1) / threads_per_block);
            threshold_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                (const ThresholdPacket<T>*)input_blob.gpu_data, (ThresholdPacket<T>*)output_blob.gpu_data, count, threshold);
        }
        else
        {
            const int plane = input_blob.w * input_blob.h * input_blob.d;
            const size_t count = (size_t)plane * input_blob.c;
            const unsigned int blocks_per_grid = (unsigned int)((count + threads_per_block - 1) / threads_per_block);
            threshold_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                (const T*)input_blob.gpu_data, (T*)output_blob.gpu_data, count, plane, input_blob.cstep, output_blob.cstep, threshold);
        }
    }

    int threshold_cuda(const CudaMat& input_blob, CudaMat& output_blob, float threshold, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Threshold %s failed  get_stream returned %d", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", ret);
            return ret;
        }
        if (input_blob.elemsize == 4u)
            threshold_launch<float>(input_blob, output_blob, threshold, stream);
        else if (opt.use_bf16_storage)
            threshold_launch<unsigned short>(input_blob, output_blob, threshold, stream);
        else
            threshold_launch<__half>(input_blob, output_blob, threshold, stream);

        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Threshold %s failed  kernel launch failed  %s", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
