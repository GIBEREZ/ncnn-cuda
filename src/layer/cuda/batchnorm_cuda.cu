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

    template<typename T>
    __global__ static void batchnorm_inplace_planes_kernel(T* values, const float* a, const float* b,
            int size, size_t stride, int tiles_per_plane)
    {
        const int plane = blockIdx.x / tiles_per_plane;
        const int tile = blockIdx.x - plane * tiles_per_plane;
        const int index = tile * blockDim.x + threadIdx.x;
        if (index < size)
        {
            const size_t offset = (size_t)plane * stride + index;
            values[offset] = b[plane] * values[offset] + a[plane];
        }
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
    static int batchnorm_launch(CudaMat& input_blob, const CudaMat& a_data, const CudaMat& b_data)
    {
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.elemsize != sizeof(T))
            return -100;
        if (a_data.empty() || b_data.empty() || !a_data.gpu_data || !b_data.gpu_data
                || a_data.elemsize != sizeof(float) || b_data.elemsize != sizeof(float))
            return -100;

        const int threads_per_block = 256;
        T* values = static_cast<T*>(input_blob.gpu_data);
        const float* a = static_cast<const float*>(a_data.gpu_data);
        const float* b = static_cast<const float*>(b_data.gpu_data);

        if (input_blob.dims == 1)
        {
            if (input_blob.w <= 0)
                return 0;
            const int blocks_per_grid = (input_blob.w + threads_per_block - 1) / threads_per_block;
            batchnorm_inplace_elements_kernel<<<blocks_per_grid, threads_per_block>>>(values, a, b, input_blob.w);
            return batchnorm_cuda_launch_check();
        }

        if (input_blob.dims == 2)
        {
            if (input_blob.w <= 0 || input_blob.h <= 0)
                return 0;
            const int tiles_per_plane = (input_blob.w + threads_per_block - 1) / threads_per_block;
            const int blocks_per_grid = tiles_per_plane * input_blob.h;
            batchnorm_inplace_planes_kernel<<<blocks_per_grid, threads_per_block>>>(
                values, a, b, input_blob.w, (size_t)input_blob.w, tiles_per_plane);
            return batchnorm_cuda_launch_check();
        }

        if (input_blob.dims == 3 || input_blob.dims == 4)
        {
            const int plane_size = input_blob.w * input_blob.h * input_blob.d;
            if (plane_size <= 0 || input_blob.c <= 0)
                return 0;
            const int tiles_per_plane = (plane_size + threads_per_block - 1) / threads_per_block;
            const int blocks_per_grid = tiles_per_plane * input_blob.c;
            batchnorm_inplace_planes_kernel<<<blocks_per_grid, threads_per_block>>>(
                values, a, b, plane_size, input_blob.cstep, tiles_per_plane);
            return batchnorm_cuda_launch_check();
        }

        return -100;
    }

    int batchnorm_cuda_inplace(CudaMat& input_blob, const CudaMat& a_data, const CudaMat& b_data, const Option& opt)
    {
        if (input_blob.elemsize == sizeof(float))
            return batchnorm_launch<float>(input_blob, a_data, b_data);
        if (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
            return -100;
        if (opt.use_bf16_storage)
            return batchnorm_launch<BatchNormStorage16<true>>(input_blob, a_data, b_data);
        return batchnorm_launch<BatchNormStorage16<false>>(input_blob, a_data, b_data);
    }

} // namespace ncnn

#endif // NCNN_CUDA
