// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "batchnorm_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    __global__ static void batchnorm_inplace_elements_kernel(float* values, const float* a, const float* b, int count)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < count)
            values[index] = b[index] * values[index] + a[index];
    }

    __global__ static void batchnorm_inplace_planes_kernel(float* values, const float* a, const float* b,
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

    int batchnorm_cuda_inplace(CudaMat& input_blob, const CudaMat& a_data, const CudaMat& b_data)
    {
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.elemsize != sizeof(float))
            return -100;
        if (a_data.empty() || b_data.empty() || !a_data.gpu_data || !b_data.gpu_data
                || a_data.elemsize != sizeof(float) || b_data.elemsize != sizeof(float))
            return -100;

        const int threads_per_block = 256;
        float* values = static_cast<float*>(input_blob.gpu_data);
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

} // namespace ncnn

#endif // NCNN_CUDA
