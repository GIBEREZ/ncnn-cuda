// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "shufflechannel_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

namespace {

// Each channel is a point in the group x channels-per-group matrix.
// Its transpose changes only the two strides, leaving the spatial axis contiguous.
template<typename Vec, typename T>
__global__ void shufflechannel_kernel(const Vec* __restrict__ bottom,
                                      Vec* __restrict__ top,
                                      unsigned major_count,
                                      size_t src_major, size_t src_minor,
                                      size_t dst_major, size_t dst_minor,
                                      unsigned vectors, unsigned tail)
{
    const unsigned major = blockIdx.x * blockDim.y + threadIdx.y;
    if (major >= major_count)
        return;

    const unsigned minor = blockIdx.y;
    const Vec* src = bottom + major * src_major + minor * src_minor;
    Vec* dst = top + major * dst_major + minor * dst_minor;

    // Only extraordinarily long planes need more than one pass over grid.z.
    for (unsigned i = blockIdx.z * blockDim.x + threadIdx.x; i < vectors; i += gridDim.z * blockDim.x)
        dst[i] = src[i];

    if constexpr (sizeof(Vec) > sizeof(T))
    {
        // The channel gap can belong to another view. Copy only valid lanes.
        if (blockIdx.z == 0 && threadIdx.x < tail)
            reinterpret_cast<T*>(dst + vectors)[threadIdx.x] = reinterpret_cast<const T*>(src + vectors)[threadIdx.x];
    }
}

template<typename Vec, typename T>
static void launch_shufflechannel(const CudaMat& input_blob, CudaMat& output_blob,
                                  unsigned groups, unsigned channels_per_group, unsigned plane, cudaStream_t stream)
{
    constexpr unsigned lanes = sizeof(Vec) / sizeof(T);
    const unsigned vectors = plane / lanes;
    const unsigned tail = plane % lanes;
    const unsigned work = vectors > tail ? vectors : tail;
    unsigned width = 1;
    while (width < work && width < 256)
        width *= 2;

    // Place the longer channel axis on grid.x. The shorter axis is at most
    // sqrt(INT_MAX), so even very wide tensors fit grid.y without flattening.
    const bool major_is_group = groups > channels_per_group;
    const unsigned major = major_is_group ? groups : channels_per_group;
    const unsigned minor = major_is_group ? channels_per_group : groups;
    const size_t src_step = input_blob.cstep / lanes;
    const size_t dst_step = output_blob.cstep / lanes;
    const size_t src_major = major_is_group ? channels_per_group * src_step : src_step;
    const size_t src_minor = major_is_group ? src_step : channels_per_group * src_step;
    const size_t dst_major = major_is_group ? dst_step : groups * dst_step;
    const size_t dst_minor = major_is_group ? groups * dst_step : dst_step;

    // Share a block across short channels instead of launching one block per channel.
    const unsigned rows = width < 64 ? 64 / width : 1;
    const unsigned tiles = (work + width - 1) / width;
    const dim3 threads_per_block(width, rows);
    const dim3 blocks_per_grid((major + rows - 1) / rows, minor, tiles < 65535 ? tiles : 65535);

    shufflechannel_kernel<Vec, T><<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const Vec*>(input_blob.gpu_data), static_cast<Vec*>(output_blob.gpu_data),
        major, src_major, src_minor, dst_major, dst_minor, vectors, tail);
}

static bool vector_aligned(const CudaMat& blob)
{
    // Owned CudaMat allocations have 16-byte aligned channels. Borrowed
    // views can have an element offset or an arbitrary channel stride.
    return blob.refcount || ((reinterpret_cast<uintptr_t>(blob.gpu_data) | (blob.cstep * blob.elemsize)) & 15u) == 0;
}

template<typename T>
static void dispatch_shufflechannel(const CudaMat& input_blob, CudaMat& output_blob, int group, int reverse, cudaStream_t stream)
{
    const unsigned other = input_blob.c / group;
    const unsigned groups = reverse ? other : group;
    const unsigned channels_per_group = reverse ? group : other;
    const unsigned plane = (unsigned)input_blob.w * input_blob.h * input_blob.d;

    if (plane >= sizeof(uint4) / sizeof(T) && vector_aligned(input_blob) && vector_aligned(output_blob))
        launch_shufflechannel<uint4, T>(input_blob, output_blob, groups, channels_per_group, plane, stream);
    else
        launch_shufflechannel<T, T>(input_blob, output_blob, groups, channels_per_group, plane, stream);
}

} // namespace

int shufflechannel_cuda(const CudaMat& input_blob, CudaMat& output_blob, int group, int reverse, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (input_blob.elemsize == 1u)
        dispatch_shufflechannel<unsigned char>(input_blob, output_blob, group, reverse, stream);
    else if (input_blob.elemsize == 2u)
        dispatch_shufflechannel<unsigned short>(input_blob, output_blob, group, reverse, stream);
    else
        dispatch_shufflechannel<unsigned int>(input_blob, output_blob, group, reverse, stream);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA ShuffleChannel forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
