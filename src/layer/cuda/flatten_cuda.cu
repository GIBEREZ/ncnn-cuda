// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flatten_cuda.h"

#if NCNN_CUDA

#include <algorithm>
#include <cuda_runtime.h>

namespace ncnn {

template<typename T, typename Vec4>
__global__ void flatten_channel_copy_kernel(const T* __restrict__ bottom_blob_data,
                                           T* __restrict__ top_blob_data,
                                           int channel_size,
                                           size_t bottom_cstep,
                                           int channels)
{
    const int vector_count = channel_size >> 2;
    const int vector_index_begin = blockIdx.x * blockDim.x + threadIdx.x;

    for (int q = blockIdx.y; q < channels; q += gridDim.y)
    {
        for (int i = vector_index_begin; i < vector_count; i += gridDim.x * blockDim.x)
        {
            const int spatial = i << 2;
            const Vec4 v = *reinterpret_cast<const Vec4*>(bottom_blob_data + (size_t)q * bottom_cstep + spatial);
            T* outptr = top_blob_data + (size_t)q * channel_size + spatial;
            outptr[0] = v.x;
            outptr[1] = v.y;
            outptr[2] = v.z;
            outptr[3] = v.w;
        }

        if (blockIdx.x == 0 && threadIdx.x == 0)
        {
            for (int spatial = vector_count << 2; spatial < channel_size; spatial++)
            {
                top_blob_data[(size_t)q * channel_size + spatial] =
                    bottom_blob_data[(size_t)q * bottom_cstep + spatial];
            }
        }
    }
}

int flatten_cuda(const CudaMat& input_blob, CudaMat& output_blob)
{
    const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
    const int threads_per_block = 256;
    const int vector_count = (int)(channel_size >> 2);
    const int grid_x = std::max(1, (vector_count + threads_per_block - 1) / threads_per_block);
    const int grid_y = std::min(input_blob.c, 65535);
    const dim3 blocks_per_grid(grid_x, grid_y);

    if (input_blob.elemsize == 4u)
    {
        flatten_channel_copy_kernel<float, float4><<<blocks_per_grid, threads_per_block>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            (int)channel_size,
            input_blob.cstep,
            input_blob.c);
    }
    else if (input_blob.elemsize == 2u)
    {
        flatten_channel_copy_kernel<unsigned short, ushort4><<<blocks_per_grid, threads_per_block>>>(
            static_cast<const unsigned short*>(input_blob.gpu_data),
            static_cast<unsigned short*>(output_blob.gpu_data),
            (int)channel_size,
            input_blob.cstep,
            input_blob.c);
    }
    else
    {
        flatten_channel_copy_kernel<unsigned char, uchar4><<<blocks_per_grid, threads_per_block>>>(
            static_cast<const unsigned char*>(input_blob.gpu_data),
            static_cast<unsigned char*>(output_blob.gpu_data),
            (int)channel_size,
            input_blob.cstep,
            input_blob.c);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  kernel launch: %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
