// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flatten_cuda.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <limits.h>

#if NCNN_CUDA

namespace ncnn {

__global__ void flatten_channel_copy_fp32_kernel(const float* __restrict__ bottom_blob_data,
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

__global__ void flatten_channel_copy_u8_kernel(const unsigned char* __restrict__ bottom_blob_data,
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

int flatten_cuda(const CudaMat& input_blob, CudaMat& output_blob)
{
    if (input_blob.empty() || input_blob.gpu_data == nullptr)
        return -100;

    if ((input_blob.elemsize != 1u && input_blob.elemsize != 4u) || input_blob.dims < 1 || input_blob.dims > 4)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  unsupported dims=%d elemsize=%zu", input_blob.dims, input_blob.elemsize);
        return -1;
    }

    if (input_blob.dims == 1)
    {
        output_blob = input_blob;
        return 0;
    }

    const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
    const size_t total = channel_size * input_blob.c;
    if (channel_size == 0 || total > INT_MAX)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  invalid shape w=%d,h=%d,d=%d,c=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c);
        return -1;
    }

    const size_t out_cstep = alignSize(total * input_blob.elemsize, 16) / input_blob.elemsize;

    if (input_blob.c == 1 || input_blob.cstep == channel_size)
    {
        output_blob = input_blob;
        output_blob.dims = 1;
        output_blob.w = (int)total;
        output_blob.h = 1;
        output_blob.d = 1;
        output_blob.c = 1;
        output_blob.cstep = out_cstep;
        return 0;
    }

    const bool reuse_output = output_blob.dims == 1
                              && output_blob.w == (int)total
                              && output_blob.elemsize == input_blob.elemsize
                              && output_blob.cstep == out_cstep
                              && output_blob.gpu_data != nullptr
                              && output_blob.gpu_data != input_blob.gpu_data;

    if (!reuse_output)
    {
        output_blob.create((int)total, input_blob.elemsize);
        if (output_blob.empty() || output_blob.gpu_data == nullptr)
            return -100;
    }

    const int block_size = 256;
    const int vector_count = (int)(channel_size >> 2);
    const int grid_x = std::max(1, (vector_count + block_size - 1) / block_size);
    const int grid_y = std::min(input_blob.c, 65535);

    if (input_blob.elemsize == 4u)
    {
        flatten_channel_copy_fp32_kernel<<<dim3(grid_x, grid_y), block_size>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            (int)channel_size,
            input_blob.cstep,
            input_blob.c);
    }
    else
    {
        flatten_channel_copy_u8_kernel<<<dim3(grid_x, grid_y), block_size>>>(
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
