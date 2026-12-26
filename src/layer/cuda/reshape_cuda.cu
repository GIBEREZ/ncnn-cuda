// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reshape_cuda.h"

#if NCNN_CUDA
#include <cuda_runtime.h>
#include <limits.h>

namespace ncnn {

// A single padded side (or equal channel sizes) needs only a strided row copy.
template<typename T>
__global__ void reshape_channel_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                       size_t span, size_t in_step, size_t out_step, unsigned int channels)
{
    const size_t x = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= span)
        return;

    for (unsigned int q = blockIdx.y; q < channels; q += gridDim.y)
        dst[q * out_step + x] = src[q * in_step + x];
}

// Short channels share blocks. When both sides have different channel boundaries,
// count the gaps crossed by each logical index independently.
template<typename T, typename Index>
__global__ void reshape_kernel(const T* __restrict__ src, T* __restrict__ dst, Index total,
                               Index in_plane, size_t in_gap, Index out_plane, size_t out_gap)
{
    const Index i = (Index)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;

    const size_t from = in_gap ? i + (i / in_plane) * in_gap : i;
    const size_t to = out_gap ? i + (i / out_plane) * out_gap : i;
    dst[to] = src[from];
}

template<typename T>
static void launch_reshape(const CudaMat& input_blob, CudaMat& output_blob,
                           size_t in_bytes, size_t in_gap_bytes, size_t out_bytes, size_t out_gap_bytes, cudaStream_t stream)
{
    const T* src = static_cast<const T*>(input_blob.gpu_data);
    T* dst = static_cast<T*>(output_blob.gpu_data);
    const size_t in_plane = in_bytes / sizeof(T);
    const size_t out_plane = out_bytes / sizeof(T);
    const size_t in_gap = in_gap_bytes / sizeof(T);
    const size_t out_gap = out_gap_bytes / sizeof(T);
    const size_t span = in_gap ? in_plane : out_plane;

    if (span >= 16 && (!in_gap || !out_gap || in_plane == out_plane))
    {
        const unsigned int channels = in_gap ? input_blob.c : output_blob.c;
        const unsigned int threads_per_block = span <= 32 ? 32 : span <= 64 ? 64 : 128;
        const dim3 blocks_per_grid((unsigned int)((span + threads_per_block - 1) / threads_per_block),
                                   channels < 65535 ? channels : 65535);
        reshape_channel_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, span, span + in_gap, span + out_gap, channels);
        return;
    }

    const size_t total = in_plane * input_blob.c;
    const unsigned int threads_per_block = 128;
    const unsigned int blocks_per_grid = (unsigned int)((total + threads_per_block - 1) / threads_per_block);
    if (total <= UINT_MAX)
        reshape_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, (unsigned int)total, (unsigned int)in_plane, in_gap, (unsigned int)out_plane, out_gap);
    else
        reshape_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, total, in_plane, in_gap, out_plane, out_gap);
}

int reshape_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Reshape forward failed  get_stream returned %d", ret);
        return ret;
    }

    const size_t in_plane = (size_t)input_blob.w * input_blob.h * input_blob.d;
    const size_t out_plane = (size_t)output_blob.w * output_blob.h * output_blob.d;
    const size_t elemsize = input_blob.elemsize;
    if ((input_blob.c > 1 && input_blob.cstep < in_plane)
        || input_blob.alloc_bytes < ((input_blob.c - 1) * input_blob.cstep + in_plane) * elemsize)
    {
        NCNN_LOGE("  *  CUDA Reshape forward failed  invalid input channel stride or allocation size");
        return -1;
    }

    const size_t in_bytes = in_plane * elemsize;
    const size_t out_bytes = out_plane * elemsize;
    // A reused destination may have a larger pitch than a freshly allocated tensor.
    const size_t in_gap = input_blob.c > 1 ? (input_blob.cstep - in_plane) * elemsize : 0;
    const size_t out_gap = output_blob.c > 1 ? (output_blob.cstep - out_plane) * elemsize : 0;

    // Only group whole chunks that cannot straddle either side's channel boundary.
    size_t alignment = in_bytes | out_bytes | in_gap | out_gap;
    if (!input_blob.refcount)
        alignment |= (size_t)input_blob.gpu_data;
    if (!output_blob.refcount)
        alignment |= (size_t)output_blob.gpu_data;

    if ((alignment & 15) == 0)
        launch_reshape<uint4>(input_blob, output_blob, in_bytes, in_gap, out_bytes, out_gap, stream);
    else if ((alignment & 7) == 0)
        launch_reshape<uint2>(input_blob, output_blob, in_bytes, in_gap, out_bytes, out_gap, stream);
    else if ((alignment & 3) == 0)
        launch_reshape<unsigned int>(input_blob, output_blob, in_bytes, in_gap, out_bytes, out_gap, stream);
    else if ((alignment & 1) == 0)
        launch_reshape<unsigned short>(input_blob, output_blob, in_bytes, in_gap, out_bytes, out_gap, stream);
    else
        launch_reshape<unsigned char>(input_blob, output_blob, in_bytes, in_gap, out_bytes, out_gap, stream);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Reshape forward failed  channel copy launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
