// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flatten_cuda.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <limits.h>

#if NCNN_CUDA

namespace ncnn {

__global__ void flatten_cuda_channel_copy_fp32_kernel(const float* __restrict__ bottom_blob_data,
                                                      float* __restrict__ top_blob_data,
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
            const float4 v = *reinterpret_cast<const float4*>(bottom_blob_data + (size_t)q * bottom_cstep + spatial);
            float* outptr = top_blob_data + (size_t)q * channel_size + spatial;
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

__global__ void flatten_cuda_channel_copy_u8_kernel(const unsigned char* __restrict__ bottom_blob_data,
                                                    unsigned char* __restrict__ top_blob_data,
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
            const uchar4 v = *reinterpret_cast<const uchar4*>(bottom_blob_data + (size_t)q * bottom_cstep + spatial);
            unsigned char* outptr = top_blob_data + (size_t)q * channel_size + spatial;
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

int flatten_cuda(const CudaMat& bottom_blob, CudaMat& top_blob)
{
    if (bottom_blob.empty() || bottom_blob.gpu_data == nullptr)
        return -100;

    if ((bottom_blob.elemsize != 1u && bottom_blob.elemsize != 4u) || bottom_blob.dims < 1 || bottom_blob.dims > 4)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  unsupported dims=%d elemsize=%zu", bottom_blob.dims, bottom_blob.elemsize);
        return -1;
    }

    if (bottom_blob.dims == 1)
    {
        top_blob = bottom_blob;
        return 0;
    }

    const size_t channel_size = (size_t)bottom_blob.w * bottom_blob.h * bottom_blob.d;
    const size_t total = channel_size * bottom_blob.c;
    if (channel_size == 0 || total > INT_MAX)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  invalid shape w=%d,h=%d,d=%d,c=%d", bottom_blob.w, bottom_blob.h, bottom_blob.d, bottom_blob.c);
        return -1;
    }

    const size_t out_cstep = alignSize(total * bottom_blob.elemsize, 16) / bottom_blob.elemsize;

    if (bottom_blob.c == 1 || bottom_blob.cstep == channel_size)
    {
        top_blob = bottom_blob;
        top_blob.dims = 1;
        top_blob.w = (int)total;
        top_blob.h = 1;
        top_blob.d = 1;
        top_blob.c = 1;
        top_blob.cstep = out_cstep;
        return 0;
    }

    const bool reuse_output = top_blob.dims == 1
                              && top_blob.w == (int)total
                              && top_blob.elemsize == bottom_blob.elemsize
                              && top_blob.cstep == out_cstep
                              && top_blob.gpu_data != nullptr
                              && top_blob.gpu_data != bottom_blob.gpu_data;

    if (!reuse_output)
    {
        top_blob.create((int)total, bottom_blob.elemsize);
        if (top_blob.empty() || top_blob.gpu_data == nullptr)
            return -100;
    }

    const int block_size = 256;
    const int vector_count = (int)(channel_size >> 2);
    const int grid_x = std::max(1, (vector_count + block_size - 1) / block_size);
    const int grid_y = std::min(bottom_blob.c, 65535);

    if (bottom_blob.elemsize == 4u)
    {
        flatten_cuda_channel_copy_fp32_kernel<<<dim3(grid_x, grid_y), block_size>>>(
            static_cast<const float*>(bottom_blob.gpu_data),
            static_cast<float*>(top_blob.gpu_data),
            (int)channel_size,
            bottom_blob.cstep,
            bottom_blob.c);
    }
    else
    {
        flatten_cuda_channel_copy_u8_kernel<<<dim3(grid_x, grid_y), block_size>>>(
            static_cast<const unsigned char*>(bottom_blob.gpu_data),
            static_cast<unsigned char*>(top_blob.gpu_data),
            (int)channel_size,
            bottom_blob.cstep,
            bottom_blob.c);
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
