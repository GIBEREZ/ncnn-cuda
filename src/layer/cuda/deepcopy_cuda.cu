// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deepcopy_cuda.h"

#include <cuda_runtime.h>
#include <limits.h>

#if NCNN_CUDA

namespace ncnn {

static bool deepcopy_output_matches(const CudaMat& bottom_blob, const CudaMat& top_blob)
{
    return top_blob.dims == bottom_blob.dims
           && top_blob.w == bottom_blob.w
           && top_blob.h == bottom_blob.h
           && top_blob.d == bottom_blob.d
           && top_blob.c == bottom_blob.c
           && top_blob.elemsize == bottom_blob.elemsize
           && top_blob.cstep >= (size_t)bottom_blob.w * bottom_blob.h * bottom_blob.d
           && top_blob.gpu_data != nullptr;
}

int deepcopy_cuda(const CudaMat& bottom_blob, CudaMat& top_blob)
{
    if (bottom_blob.empty() || bottom_blob.gpu_data == nullptr)
        return -100;

    if (&bottom_blob == &top_blob)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  input and output blob are the same object");
        return -1;
    }

    if (bottom_blob.dims < 1 || bottom_blob.dims > 4 || bottom_blob.elemsize == 0
        || bottom_blob.w <= 0 || bottom_blob.h <= 0 || bottom_blob.d <= 0 || bottom_blob.c <= 0)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  invalid shape w=%d,h=%d,d=%d,c=%d,dims=%d elemsize=%zu",
                  bottom_blob.w, bottom_blob.h, bottom_blob.d, bottom_blob.c, bottom_blob.dims, bottom_blob.elemsize);
        return -1;
    }

    const size_t channel_size = (size_t)bottom_blob.w * bottom_blob.h * bottom_blob.d;
    if (channel_size > (size_t)INT_MAX || bottom_blob.cstep < channel_size)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  invalid cstep=%zu for channel_size=%zu",
                  bottom_blob.cstep, channel_size);
        return -1;
    }

    if (!deepcopy_output_matches(bottom_blob, top_blob) || top_blob.gpu_data == bottom_blob.gpu_data)
    {
        top_blob.create_like(bottom_blob);
        if (top_blob.empty() || top_blob.gpu_data == nullptr)
            return -100;
    }

    if (top_blob.gpu_data == bottom_blob.gpu_data)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  input and output storage are not independent");
        return -1;
    }

    cudaError_t err;
    if (bottom_blob.cstep == top_blob.cstep)
    {
        const size_t bytes = bottom_blob.cstep * bottom_blob.c * bottom_blob.elemsize;
        err = cudaMemcpyAsync(top_blob.gpu_data, bottom_blob.gpu_data, bytes, cudaMemcpyDeviceToDevice, 0);
    }
    else
    {
        const size_t width_bytes = channel_size * bottom_blob.elemsize;
        const size_t src_pitch = bottom_blob.cstep * bottom_blob.elemsize;
        const size_t dst_pitch = top_blob.cstep * top_blob.elemsize;
        err = cudaMemcpy2DAsync(top_blob.gpu_data, dst_pitch, bottom_blob.gpu_data, src_pitch,
                               width_bytes, bottom_blob.c, cudaMemcpyDeviceToDevice, 0);
    }

    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  device copy: %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
