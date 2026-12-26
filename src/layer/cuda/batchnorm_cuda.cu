// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "batchnorm_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    // Storage only. Match NCNN BF16 rounding, including halfway values.
    template<bool bf16>
    struct BatchNormStorage16
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        }

        __device__ void operator=(float value)
        {
            bits = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
        }
    };

    template<typename T>
    __global__ static void batchnorm_inplace_elements_kernel(T* values, const float* a, const float* b, int count)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < count)
            values[index] = b[index] * values[index] + a[index];
    }

    // Map short planes to rows of a block. Grid x also accommodates more
    // planes than the CUDA grid y limit, even for wide rows.
    template<typename T>
    __global__ static void batchnorm_inplace_rows_kernel(T* values, const float* a, const float* b,
            unsigned size, size_t stride, unsigned planes)
    {
        const unsigned plane = blockIdx.x * blockDim.y + threadIdx.y;
        if (plane >= planes)
            return;

        T* row = values + (size_t)plane * stride;
        const float bias = a[plane];
        const float scale = b[plane];
        for (unsigned index = threadIdx.x; index < size; index += blockDim.x)
            row[index] = scale * row[index] + bias;
    }

    template<typename T, int lanes>
    struct alignas(lanes * sizeof(T)) BatchNormVector
    {
        T data[lanes];
    };

    template<typename T, int lanes>
    __global__ static void batchnorm_inplace_planes_kernel(T* values, const float* a, const float* b,
            unsigned size, size_t stride)
    {
        const unsigned plane = blockIdx.y;
        const unsigned index = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
        if (index >= size)
            return;

        T* ptr = values + (size_t)plane * stride + index;
        const float bias = a[plane];
        const float scale = b[plane];
        if (lanes > 1 && index + lanes > size)
        {
            // The last partial vector must not touch the next row or view padding.
            for (unsigned i = 0; i < size - index; ++i)
                ptr[i] = scale * ptr[i] + bias;
            return;
        }

        typedef BatchNormVector<T, lanes> Vec;
        Vec v = *reinterpret_cast<const Vec*>(ptr);
        #pragma unroll
        for (int i = 0; i < lanes; ++i)
            v.data[i] = scale * v.data[i] + bias;
        *reinterpret_cast<Vec*>(ptr) = v;
    }

    static int batchnorm_cuda_launch_check()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA BatchNorm inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<typename T>
    static int batchnorm_launch(CudaMat& input_blob, const CudaMat& a_data, const CudaMat& b_data, cudaStream_t stream)
    {
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.elemsize != sizeof(T))
            return -100;
        if (a_data.empty() || b_data.empty() || !a_data.gpu_data || !b_data.gpu_data
                || a_data.elemsize != sizeof(float) || b_data.elemsize != sizeof(float))
            return -100;

        T* values = static_cast<T*>(input_blob.gpu_data);
        const float* a = static_cast<const float*>(a_data.gpu_data);
        const float* b = static_cast<const float*>(b_data.gpu_data);

        if (input_blob.dims == 1)
        {
            if (input_blob.w <= 0)
                return 0;
            const int threads_per_block = 256;
            const int blocks_per_grid = 1 + (input_blob.w - 1) / threads_per_block;
            batchnorm_inplace_elements_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(values, a, b, input_blob.w);
            return batchnorm_cuda_launch_check();
        }

        if (input_blob.dims < 2 || input_blob.dims > 4)
            return -100;

        const bool rows = input_blob.dims == 2;
        const int size = rows ? input_blob.w : input_blob.w * input_blob.h * input_blob.d;
        const int planes = rows ? input_blob.h : input_blob.c;
        const size_t stride = rows ? (size_t)size : input_blob.cstep;
        if (size <= 0 || planes <= 0)
            return 0;

        if (size <= 32 || planes > 65535)
        {
            unsigned width = 1;
            while (width < (unsigned)size && width < 128)
                width *= 2;
            const dim3 threads_per_block(width, 128 / width);
            const int blocks_per_grid = 1 + (planes - 1) / threads_per_block.y;
            batchnorm_inplace_rows_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(values, a, b, size, stride, planes);
            return batchnorm_cuda_launch_check();
        }

        // Full CudaMat allocations and channel starts are aligned. Rows in
        // a matrix and non-owning views can have arbitrary element strides.
        const bool aligned = input_blob.refcount ? (!rows || size % 4 == 0)
            : (reinterpret_cast<size_t>(values) % (4 * sizeof(T)) == 0 && stride % 4 == 0);
        const int threads_per_block = size <= 256 ? 64 : 128;
        const int tile = threads_per_block * (aligned ? 4 : 1);
        const dim3 blocks_per_grid(1 + (size - 1) / tile, planes);
        if (aligned)
            batchnorm_inplace_planes_kernel<T, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(values, a, b, size, stride);
        else
            batchnorm_inplace_planes_kernel<T, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(values, a, b, size, stride);
        return batchnorm_cuda_launch_check();
    }

    int batchnorm_cuda_inplace(CudaMat& input_blob, const CudaMat& a_data, const CudaMat& b_data, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA BatchNorm inplace failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        if (input_blob.elemsize == sizeof(float))
            return batchnorm_launch<float>(input_blob, a_data, b_data, stream);
        if (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
            return -100;
        if (opt.use_bf16_storage)
            return batchnorm_launch<BatchNormStorage16<true>>(input_blob, a_data, b_data, stream);
        return batchnorm_launch<BatchNormStorage16<false>>(input_blob, a_data, b_data, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
