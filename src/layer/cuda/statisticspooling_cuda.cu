// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "statisticspooling_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ float statisticspooling_read(T value)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return __uint_as_float((unsigned int)value << 16);
        else
            return (float)value;
    }

    template<typename T>
    static __device__ __forceinline__ T statisticspooling_write(float value)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
        else
            return (T)value;
    }

    // All participating blocks are full warps. Only active tensor values enter the sums.
    static __device__ __forceinline__ float block_sum(float value)
    {
        __shared__ float partial[32];
        const unsigned int lane = threadIdx.x & 31;
        const unsigned int warp = threadIdx.x >> 5;
        for (int offset = 16; offset; offset >>= 1)
            value += __shfl_down_sync(0xffffffffu, value, offset);
        if (lane == 0)
            partial[warp] = value;
        __syncthreads();
        if (warp == 0)
        {
            value = lane < blockDim.x / 32 ? partial[lane] : 0.f;
            for (int offset = 16; offset; offset >>= 1)
                value += __shfl_down_sync(0xffffffffu, value, offset);
            if (lane == 0)
                partial[0] = value;
        }
        __syncthreads();
        const float sum = partial[0];
        __syncthreads();
        return sum;
    }

    template<typename T>
    static __global__ void statisticspooling_kernel(const T* src, T* dst, int plane, size_t step, bool stddev)
    {
        const T* channel = src + blockIdx.x * step;
        float sum = 0.f;
        for (unsigned int i = threadIdx.x; i < plane; i += blockDim.x)
            sum += statisticspooling_read(channel[i]);
        const float mean = block_sum(sum) / plane;
        if (!threadIdx.x)
            dst[blockIdx.x] = statisticspooling_write<T>(mean);
        if (!stddev)
            return;

        float squares = 0.f;
        for (unsigned int i = threadIdx.x; i < plane; i += blockDim.x)
        {
            const float x = statisticspooling_read(channel[i]) - mean;
            squares += x * x;
        }
        const float variance = block_sum(squares) / plane;
        if (!threadIdx.x)
            dst[blockIdx.x + gridDim.x] = statisticspooling_write<T>(sqrtf(variance));
    }

    template<typename T>
    static __global__ void statisticspooling_warp_kernel(const T* src, T* dst, int channels, int plane, size_t step, bool stddev)
    {
        const unsigned int q = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
        if (q >= channels)
            return;
        const int lane = threadIdx.x & 31;
        const T* channel = src + q * step;
        float values[4];
        float sum = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const int i = lane + k * 32;
            values[k] = i < plane ? statisticspooling_read(channel[i]) : 0.f;
            sum += values[k];
        }
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        const float mean = sum / plane;
        if (lane == 0)
            dst[q] = statisticspooling_write<T>(mean);
        if (!stddev)
            return;
        float squares = 0.f;
        #pragma unroll
        for (int k = 0; k < 4; ++k)
        {
            const float delta = lane + k * 32 < plane ? values[k] - mean : 0.f;
            squares += delta * delta;
        }
        for (int offset = 16; offset; offset >>= 1)
            squares += __shfl_down_sync(0xffffffffu, squares, offset);
        if (lane == 0)
            dst[q + channels] = statisticspooling_write<T>(sqrtf(squares / plane));
    }

    template<typename T>
    struct alignas(4 * sizeof(T)) StatisticsPoolingPacket
    {
        T values[4];
    };

    // Four independent accumulators break the load/add dependency chain. Only
    // full packets use the vector path, with up to three valid elements left.
    template<typename T, bool center>
    static __device__ __forceinline__ float statisticspooling_sum(const T* channel, unsigned int plane, float mean)
    {
        const auto* packets = reinterpret_cast<const StatisticsPoolingPacket<T>*>(channel);
        float sums[4] = {};
        for (unsigned int j = threadIdx.x; j < plane / 4; j += blockDim.x)
        {
            const StatisticsPoolingPacket<T> packet = packets[j];
            #pragma unroll
            for (int k = 0; k < 4; ++k)
            {
                const float value = statisticspooling_read(packet.values[k]);
                if constexpr (center)
                {
                    const float delta = value - mean;
                    sums[k] += delta * delta;
                }
                else
                    sums[k] += value;
            }
        }
        float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        if (threadIdx.x < plane % 4)
        {
            const float value = statisticspooling_read(channel[plane / 4 * 4 + threadIdx.x]);
            const float delta = value - mean;
            sum += center ? delta * delta : value;
        }
        return block_sum(sum);
    }

    template<typename T>
    static __global__ void statisticspooling_vector_kernel(const T* src, T* dst, unsigned int plane, size_t step, bool stddev)
    {
        const T* channel = src + blockIdx.x * step;
        const float mean = statisticspooling_sum<T, false>(channel, plane, 0.f) / plane;
        if (!threadIdx.x)
            dst[blockIdx.x] = statisticspooling_write<T>(mean);
        if (!stddev)
            return;
        const float variance = statisticspooling_sum<T, true>(channel, plane, mean) / plane;
        if (!threadIdx.x)
            dst[gridDim.x + blockIdx.x] = statisticspooling_write<T>(sqrtf(variance));
    }

    template<typename T>
    static void statisticspooling_launch(const CudaMat& input_blob, CudaMat& output_blob, bool stddev, cudaStream_t stream)
    {
        const T* src = (const T*)input_blob.gpu_data;
        T* dst = (T*)output_blob.gpu_data;
        const unsigned int plane = input_blob.w * input_blob.h * input_blob.d;
        if (plane <= 128)
        {
            const unsigned int threads_per_block = 128;
            const unsigned int blocks_per_grid = (input_blob.c + 3u) / 4;
            statisticspooling_warp_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, input_blob.c, plane, input_blob.cstep, stddev);
        }
        else if (plane >= 1024 && (input_blob.refcount || (input_blob.cstep % 4 == 0 && (uintptr_t)src % (sizeof(T) * 4) == 0)))
        {
            const unsigned int threads_per_block = input_blob.c <= 32 && plane >= 8192 ? 1024 : 256;
            const unsigned int blocks_per_grid = input_blob.c;
            statisticspooling_vector_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, plane, input_blob.cstep, stddev);
        }
        else
        {
            const unsigned int threads_per_block = 256;
            const unsigned int blocks_per_grid = input_blob.c;
            statisticspooling_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, plane, input_blob.cstep, stddev);
        }
    }

    int statisticspooling_cuda(const CudaMat& input_blob, CudaMat& output_blob, bool stddev, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA StatisticsPooling forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 4u)
            statisticspooling_launch<float>(input_blob, output_blob, stddev, stream);
        else if (opt.use_bf16_storage)
            statisticspooling_launch<unsigned short>(input_blob, output_blob, stddev, stream);
        else
            statisticspooling_launch<__half>(input_blob, output_blob, stddev, stream);

        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA StatisticsPooling forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
