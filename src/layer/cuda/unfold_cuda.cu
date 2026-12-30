// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "unfold_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

    // A unit window with unit strides flattens a channel into one row.
    // Keep channel padding on the input side only.
    template<typename T>
    static __global__ void unfold_unit_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                              unsigned columns, size_t cstep)
    {
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < columns)
            dst[(size_t)blockIdx.y * columns + i] = src[blockIdx.y * cstep + i];
    }

    template<typename T>
    __global__ void unfold_kernel(const T* __restrict__ input, T* __restrict__ output,
                                  int w, int h, size_t cstep, int columns, int rows, int outw,
                                  int kernel_w, int kernel_h, int dilation_w, int dilation_h,
                                  int stride_w, int stride_h, int left, int top, T padding)
    {
        const int column = blockIdx.x * blockDim.x + threadIdx.x;
        if (column >= columns)
            return;

        const int origin_x = column % outw * stride_w - left;
        const int origin_y = column / outw * stride_h - top;
        // Each row gathers one kernel position of one channel, with padding fused into the load.
        for (unsigned int row = blockIdx.y * blockDim.y + threadIdx.y; row < (unsigned int)rows; row += gridDim.y * blockDim.y)
        {
            const int q = row / (kernel_w * kernel_h);
            const int x = origin_x + (int)row % kernel_w * dilation_w;
            const int y = origin_y + (int)row / kernel_w % kernel_h * dilation_h;
            T value = padding;
            if ((unsigned int)x < (unsigned int)w && (unsigned int)y < (unsigned int)h)
                value = input[(size_t)q * cstep + (size_t)y * w + x];
            output[(size_t)row * columns + column] = value;
        }
    }

    // Map a thread to a full window. Each tap still produces a contiguous run
    // of output columns across a warp, with one shared origin per window.
    template<int K, typename T>
    __global__ void unfold_window_kernel(const T* __restrict__ input, T* __restrict__ output,
                                     int w, int h, size_t cstep, int columns, int outw, int outh,
                                     int dilation_w, int dilation_h, int stride_w, int stride_h,
                                     int left, int top, T padding)
    {
        const int ox = blockIdx.x * blockDim.x + threadIdx.x;
        const int oy = blockIdx.y * blockDim.y + threadIdx.y;
        if (ox >= outw || oy >= outh)
            return;

        const int origin_x = ox * stride_w - left;
        const int origin_y = oy * stride_h - top;
        const T* src = input + blockIdx.z * cstep;
        T* dst = output + (size_t)blockIdx.z * K * K * columns + oy * outw + ox;

        #pragma unroll
        for (int i = 0; i < K; ++i)
        {
            const int y = origin_y + i * dilation_h;
            #pragma unroll
            for (int j = 0; j < K; ++j)
            {
                const int x = origin_x + j * dilation_w;
                T value = padding;
                if ((unsigned)x < (unsigned)w && (unsigned)y < (unsigned)h)
                    value = src[(size_t)y * w + x];
                dst[(size_t)(i * K + j) * columns] = value;
            }
        }
    }

    template<int K, typename T>
    static void launch_unfold_window(const CudaMat& input_blob, CudaMat& output_blob, const Unfold& layer,
                                     int outw, int outh, int left, int top, T padding, cudaStream_t stream)
    {
        const dim3 threads_per_block(32, 4);
        const dim3 blocks_per_grid((outw + 31u) / 32, (outh + 3u) / 4, input_blob.c);
        unfold_window_kernel<K><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
            input_blob.w, input_blob.h, input_blob.cstep, output_blob.w, outw, outh,
            layer.dilation_w, layer.dilation_h, layer.stride_w, layer.stride_h, left, top, padding);
    }

    template<typename T>
    static int launch_unfold(const CudaMat& input_blob, CudaMat& output_blob, const Unfold& layer,
                              int outw, int left, int top, T padding, cudaStream_t stream)
    {
        const int outh = output_blob.w / outw;
        if (layer.kernel_w == 1 && layer.kernel_h == 1 && layer.stride_w == 1 && layer.stride_h == 1
            && left == 0 && top == 0 && outw == input_blob.w && outh == input_blob.h
            && output_blob.w >= 32 && input_blob.c <= 65535)
        {
            const unsigned lanes = sizeof(uint4) / sizeof(T);
            const unsigned threads_per_block = 128;
            const bool aligned = output_blob.w % lanes == 0
                                 && (input_blob.refcount || ((uintptr_t)input_blob.gpu_data % 16 == 0 && input_blob.cstep % lanes == 0))
                                 && (output_blob.refcount || (uintptr_t)output_blob.gpu_data % 16 == 0);
            const unsigned columns = aligned ? output_blob.w / lanes : output_blob.w;
            const dim3 blocks_per_grid((columns - 1) / threads_per_block + 1, input_blob.c);
            if (aligned)
                unfold_unit_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    static_cast<const uint4*>(input_blob.gpu_data), static_cast<uint4*>(output_blob.gpu_data),
                    columns, input_blob.cstep / lanes);
            else
                unfold_unit_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
                    columns, input_blob.cstep);
        }
        else if (layer.kernel_w == layer.kernel_h && (layer.kernel_w == 3 || layer.kernel_w == 5)
                 && input_blob.c <= 65535 && outh <= 65535 * 4)
        {
            if (layer.kernel_w == 3)
                launch_unfold_window<3>(input_blob, output_blob, layer, outw, outh, left, top, padding, stream);
            else
                launch_unfold_window<5>(input_blob, output_blob, layer, outw, outh, left, top, padding, stream);
        }
        else
        {
            const dim3 threads_per_block(32, 8);
            const unsigned int blocks_y = (output_blob.h + threads_per_block.y - 1) / threads_per_block.y;
            const dim3 blocks_per_grid((output_blob.w + threads_per_block.x - 1) / threads_per_block.x,
                                       blocks_y < 65535 ? blocks_y : 65535);
            unfold_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
                input_blob.w, input_blob.h, input_blob.cstep, output_blob.w, output_blob.h, outw,
                layer.kernel_w, layer.kernel_h, layer.dilation_w, layer.dilation_h,
                layer.stride_w, layer.stride_h, left, top, padding);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Unfold forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int unfold_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Unfold& layer,
                    int outw, int left, int top, unsigned short pad_value16, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Unfold forward failed  get_stream returned %d", ret);
            return ret;
        }

        // Padding stores its constant as a signed byte for INT8 inputs.
        if (input_blob.elemsize == 1u)
            return launch_unfold(input_blob, output_blob, layer, outw, left, top, static_cast<signed char>(layer.pad_value), stream);
        if (input_blob.elemsize == 2u)
            return launch_unfold(input_blob, output_blob, layer, outw, left, top, pad_value16, stream);
        return launch_unfold(input_blob, output_blob, layer, outw, left, top, layer.pad_value, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
