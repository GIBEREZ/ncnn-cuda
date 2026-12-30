// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cumulativesum_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/transform_output_iterator.h>
#include <limits.h>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ float cumulativesum_load(T x)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return __uint_as_float((unsigned int)x << 16);
        else
            return (float)x;
    }

    template<typename T>
    static __device__ __forceinline__ T cumulativesum_store(float x)
    {
        if constexpr (std::is_same<T, unsigned short>::value)
            return (unsigned short)((__float_as_uint(x) + 0x8000u) >> 16);
        else
            return (T)x;
    }

    template<typename T>
    struct CumulativeSumRead
    {
        __device__ float operator()(T x) const
        {
            return cumulativesum_load(x);
        }
    };

    template<typename T>
    struct CumulativeSumWrite
    {
        __device__ T operator()(float x) const
        {
            return cumulativesum_store<T>(x);
        }
    };

    // The same source and destination positions are used in-place. CUB scans
    // floats, so converting an output never rounds the running prefix.
    template<typename T>
    static cudaError_t cumulativesum_scan(void* storage, size_t& bytes, T* data, int width, cudaStream_t stream)
    {
        if constexpr (std::is_same<T, float>::value)
            return cub::DeviceScan::InclusiveSum(storage, bytes, data, data, width, stream);
        else
        {
            const auto input = thrust::make_transform_iterator(data, CumulativeSumRead<T>());
            const auto output = thrust::make_transform_output_iterator(data, CumulativeSumWrite<T>());
            return cub::DeviceScan::InclusiveSum(storage, bytes, input, output, width, stream);
        }
    }

    // A short 1-D scan fits in one block, so it needs no global prefix
    // storage and no device-wide initialization launch.
    template<int threads_per_block, typename T>
    static __global__ void cumulativesum_block_kernel(T* data, int width)
    {
        typedef cub::BlockScan<float, threads_per_block> BlockScan;
        __shared__ typename BlockScan::TempStorage storage;
        float values[4];
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int x = 4 * threadIdx.x + i;
            values[i] = x < width ? cumulativesum_load(data[x]) : 0.f;
        }
        BlockScan(storage).InclusiveSum(values, values);
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int x = 4 * threadIdx.x + i;
            if (x < width)
                data[x] = cumulativesum_store<T>(values[i]);
        }
    }

    template<typename T, int lanes>
    struct alignas(lanes * sizeof(T)) CumulativeSumVector
    {
        T v[lanes];
    };

    // Each warp scans one row. On aligned wide rows, scan small chunks in
    // registers first and communicate only their sums. The carry stays FP32.
    template<typename T, int lanes>
    static __global__ void cumulativesum_rows_kernel(T* data, int width, int rows, int rows_per_channel, size_t cstep)
    {
        const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        if (row >= rows)
            return;

        using Vector = CumulativeSumVector<T, lanes>;
        const int lane = threadIdx.x & 31;
        const int channel = row / rows_per_channel;
        Vector* ptr = reinterpret_cast<Vector*>(data + channel * cstep + (size_t)(row % rows_per_channel) * width);
        float carry = 0.f;
        for (unsigned int base = 0; base < width / lanes; base += 32)
        {
            const unsigned int x = base + lane;
            Vector v;
            float values[lanes];
            float total = 0.f;
            if (x < width / lanes)
            {
                v = ptr[x];
                #pragma unroll
                for (int i = 0; i < lanes; i++)
                {
                    total += cumulativesum_load(v.v[i]);
                    values[i] = total;
                }
            }
            #pragma unroll
            for (int delta = 1; delta < 32; delta *= 2)
            {
                const float left = __shfl_up_sync(0xffffffffu, total, delta);
                if (lane >= delta)
                    total += left;
            }

            if constexpr (lanes == 1)
            {
                v.v[0] = cumulativesum_store<T>(carry + total);
            }
            else
            {
                const float previous = __shfl_up_sync(0xffffffffu, total, 1);
                const float offset = carry + (lane ? previous : 0.f);
                if (x < width / lanes)
                {
                    #pragma unroll
                    for (int i = 0; i < lanes; i++)
                        v.v[i] = cumulativesum_store<T>(values[i] + offset);
                }
            }
            carry += __shfl_sync(0xffffffffu, total, 31);
            if (x < width / lanes)
                ptr[x] = v;
        }
    }

    // One independent column per thread, with a channel gap only between
    // planes. The axis stride itself includes the gap on the channel axis.
    template<typename T>
    static __global__ void cumulativesum_kernel(T* data, int segments, int length, int inner, int segments_per_channel, int gap, size_t stride)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= segments)
            return;

        const int outer = i / inner;
        const int channel = gap ? i / segments_per_channel : 0;
        T* column = data + i + outer * (length - 1) * inner + channel * gap;
        float prefix = cumulativesum_load(column[0]);
        #pragma unroll 4
        for (int j = 1; j < length; j++)
        {
            prefix += cumulativesum_load(column[j * stride]);
            column[j * stride] = cumulativesum_store<T>(prefix);
        }
    }

    template<typename T>
    static int cumulativesum_launch(CudaMat& input_blob, int axis, cudaStream_t stream, CudaAllocator* allocator)
    {
        T* data = static_cast<T*>(input_blob.gpu_data);
        const int dims = input_blob.dims;
        const int w = input_blob.w;
        const int scan_threads = 256;
        if (dims == 1 && w <= scan_threads * 4)
        {
            cumulativesum_block_kernel<scan_threads><<<1, scan_threads, 0, stream>>>(data, w);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  block scan launch failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }
        if (dims == 1)
        {
            size_t bytes = 0;
            cudaError_t err = cumulativesum_scan(nullptr, bytes, data, w, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  scan workspace query failed  %s", cudaGetErrorString(err));
                return -1;
            }

            CudaMat workspace;
            if (allocator && bytes <= INT_MAX - 255u)
                workspace.create((int)bytes, (size_t)1u, allocator);
            if (workspace.empty())
            {
                NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  scan workspace allocation failed");
                return -100;
            }

            err = cumulativesum_scan(workspace.gpu_data, bytes, data, w, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  inclusive scan failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        const int positive_axis = axis < 0 ? dims + axis : axis;
        const int plane = w * input_blob.h * input_blob.d;
        const bool channel_axis = dims >= 3 && positive_axis == 0;
        const int from_right = dims - 1 - positive_axis;
        const int length = channel_axis ? input_blob.c : from_right == 0 ? w : from_right == 1 ? input_blob.h : input_blob.d;
        if (length == 1)
            return 0;

        const int segments = plane * input_blob.c / length;
        const int threads_per_block = 128;
        if (from_right == 0 && w >= 16)
        {
            const int blocks_per_grid = (segments - 1) / (threads_per_block / 32) + 1;
            if (input_blob.refcount && w >= 32 * 4 && w % 4 == 0)
                cumulativesum_rows_kernel<T, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    data, w, segments, plane / w, input_blob.cstep);
            else
                cumulativesum_rows_kernel<T, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    data, w, segments, plane / w, input_blob.cstep);
        }
        else
        {
            const int inner = channel_axis ? plane : from_right == 0 ? 1 : from_right == 1 ? w : w * input_blob.h;
            const int gap = channel_axis ? 0 : (int)input_blob.cstep - plane;
            const size_t stride = channel_axis ? input_blob.cstep : (size_t)inner;
            const int blocks_per_grid = (segments - 1) / threads_per_block + 1;
            cumulativesum_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                data, segments, length, inner, channel_axis ? segments : plane / length, gap, stride);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int cumulativesum_cuda_inplace(CudaMat& input_blob, int axis, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  get_stream returned %d", ret);
            return ret;
        }

        CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        if (input_blob.elemsize == sizeof(float))
            return cumulativesum_launch<float>(input_blob, axis, stream, allocator);
        if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            return cumulativesum_launch<unsigned short>(input_blob, axis, stream, allocator);
        if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            return cumulativesum_launch<__half>(input_blob, axis, stream, allocator);

        NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  expected FP32, FP16 or BF16 with matching storage options");
        return -1;
    }

} // namespace ncnn

#endif // NCNN_CUDA
