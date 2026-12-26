// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flatten_cuda.h"

#if NCNN_CUDA

#include <algorithm>
#include <cuda_runtime.h>

namespace ncnn {

// Each thread row reads one unpadded channel. Consecutive lanes write consecutive
// elements, even when a warp spans multiple channels or the channel size is odd.
template<typename T>
__global__ void flatten_short_channels_kernel(const T* __restrict__ input_blob,
                                               T* __restrict__ output_blob,
                                               size_t input_cstep, unsigned int channels)
{
    const unsigned int q = blockIdx.x * blockDim.y + threadIdx.y;
    if (q < channels)
        output_blob[q * blockDim.x + threadIdx.x] = input_blob[q * input_cstep + threadIdx.x];
}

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

template<typename T, typename Vec4>
static int flatten_copy_cuda(const CudaMat& input_blob, CudaMat& output_blob, cudaStream_t stream)
{
    const T* input = static_cast<const T*>(input_blob.gpu_data);
    T* output = static_cast<T*>(output_blob.gpu_data);
    const int channel_size = input_blob.w * input_blob.h * input_blob.d;
    const int block_size = 256;
    if (channel_size <= block_size)
    {
        const int channels_per_block = block_size / channel_size;
        const dim3 threads_per_block(channel_size, channels_per_block);
        const int blocks_per_grid = (input_blob.c - 1) / channels_per_block + 1;
        flatten_short_channels_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, input_blob.cstep, input_blob.c);
    }
    else
    {
        const int threads_per_block = block_size;
        const int vector_count = channel_size >> 2;
        const dim3 blocks_per_grid((vector_count + threads_per_block - 1) / threads_per_block, std::min(input_blob.c, 65535));
        flatten_channel_copy_kernel<T, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, channel_size, input_blob.cstep, input_blob.c);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

int flatten_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Flatten forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (input_blob.elemsize == 4u)
        return flatten_copy_cuda<float, float4>(input_blob, output_blob, stream);
    if (input_blob.elemsize == 2u)
        return flatten_copy_cuda<unsigned short, ushort4>(input_blob, output_blob, stream);
    return flatten_copy_cuda<unsigned char, uchar4>(input_blob, output_blob, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
