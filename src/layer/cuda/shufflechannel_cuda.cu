// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "shufflechannel_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

namespace {

template<bool VECTOR, typename Vec4, typename T>
__global__ void shufflechannel_kernel(const T* __restrict__ bottom,
                                      T* __restrict__ top,
                                      int channels,
                                      int group_channels,
                                      int channels_per_group,
                                      size_t feature_elems,
                                      size_t in_cstep,
                                      size_t out_cstep)
{
    const int output_channel = blockIdx.y + blockIdx.z * gridDim.y;
    if (output_channel >= channels)
        return;

    const size_t source_channel = (size_t)(output_channel % group_channels) * channels_per_group + output_channel / group_channels;
    const T* src = bottom + source_channel * in_cstep;
    T* dst = top + (size_t)output_channel * out_cstep;

    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if constexpr (VECTOR)
    {
        const size_t vector_count = feature_elems / 4;
        if (index < vector_count)
        {
            reinterpret_cast<Vec4*>(dst)[index] = reinterpret_cast<const Vec4*>(src)[index];
            return;
        }

        if (index == vector_count)
        {
            const size_t scalar_begin = vector_count * 4;
            for (size_t i = scalar_begin; i < feature_elems; i++)
                dst[i] = src[i];
        }
    }
    else
    {
        if (index < feature_elems)
            dst[index] = src[index];
    }
}

template<typename T, typename Vec4>
static int launch_shufflechannel(const CudaMat& input_blob, CudaMat& output_blob, int group, int reverse)
{
    const int channels = input_blob.c;
    const int group_channels = reverse ? channels / group : group;
    const int channels_per_group = channels / group_channels;
    const size_t feature_elems = (size_t)input_blob.w * input_blob.h * input_blob.d;

    const int threads_per_block = 256;
    const size_t channels_per_grid = channels < 65535 ? channels : 65535;
    const size_t channel_blocks = ((size_t)channels + channels_per_grid - 1) / channels_per_grid;
    const bool vectorized = input_blob.cstep % 4 == 0 && output_blob.cstep % 4 == 0
                            && (size_t)input_blob.gpu_data % alignof(Vec4) == 0
                            && (size_t)output_blob.gpu_data % alignof(Vec4) == 0;
    const size_t work_items = vectorized ? feature_elems / 4 + (feature_elems % 4 != 0) : feature_elems;
    const dim3 blocks_per_grid((unsigned int)((work_items + threads_per_block - 1) / threads_per_block),
                               (unsigned int)channels_per_grid,
                               (unsigned int)channel_blocks);

    if (vectorized)
    {
        shufflechannel_kernel<true, Vec4><<<blocks_per_grid, threads_per_block>>>(
            static_cast<const T*>(input_blob.gpu_data),
            static_cast<T*>(output_blob.gpu_data),
            channels,
            group_channels,
            channels_per_group,
            feature_elems,
            input_blob.cstep,
            output_blob.cstep);
    }
    else
    {
        shufflechannel_kernel<false, Vec4><<<blocks_per_grid, threads_per_block>>>(
            static_cast<const T*>(input_blob.gpu_data),
            static_cast<T*>(output_blob.gpu_data),
            channels,
            group_channels,
            channels_per_group,
            feature_elems,
            input_blob.cstep,
            output_blob.cstep);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  CUDA kernel launch failed: %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace

int shufflechannel_cuda(const CudaMat& input_blob, CudaMat& output_blob, int group, int reverse)
{
    if (input_blob.elemsize == 2u)
        return launch_shufflechannel<unsigned short, ushort4>(input_blob, output_blob, group, reverse);

    return launch_shufflechannel<float, float4>(input_blob, output_blob, group, reverse);
}

} // namespace ncnn

#endif // NCNN_CUDA
