// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deepcopy_cuda.h"

#include <cuda_runtime.h>
#include <limits.h>

#if NCNN_CUDA

namespace ncnn {

static bool deepcopy_output_matches(const CudaMat& input_blob, const CudaMat& output_blob)
{
    return output_blob.dims == input_blob.dims
           && output_blob.w == input_blob.w
           && output_blob.h == input_blob.h
           && output_blob.d == input_blob.d
           && output_blob.c == input_blob.c
           && output_blob.elemsize == input_blob.elemsize
           && output_blob.cstep >= (size_t)input_blob.w * input_blob.h * input_blob.d
           && output_blob.gpu_data != nullptr;
}

int deepcopy_cuda(const CudaMat& input_blob, CudaMat& output_blob)
{
    if (input_blob.empty() || input_blob.gpu_data == nullptr)
        return -100;

    if (&input_blob == &output_blob)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  input and output blob are the same object");
        return -1;
    }

    if (input_blob.dims < 1 || input_blob.dims > 4 || input_blob.elemsize == 0
        || input_blob.w <= 0 || input_blob.h <= 0 || input_blob.d <= 0 || input_blob.c <= 0)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  invalid shape w=%d,h=%d,d=%d,c=%d,dims=%d elemsize=%zu",
                  input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims, input_blob.elemsize);
        return -1;
    }

    const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
    if (channel_size > (size_t)INT_MAX || input_blob.cstep < channel_size)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  invalid cstep=%zu for channel_size=%zu",
                  input_blob.cstep, channel_size);
        return -1;
    }

    if (!deepcopy_output_matches(input_blob, output_blob) || output_blob.gpu_data == input_blob.gpu_data)
    {
        output_blob.create_like(input_blob);
        if (output_blob.empty() || output_blob.gpu_data == nullptr)
            return -100;
    }

    if (output_blob.gpu_data == input_blob.gpu_data)
    {
        NCNN_LOGE("  *  CUDA DeepCopy forward failed  input and output storage are not independent");
        return -1;
    }

    cudaError_t err;
    if (input_blob.cstep == output_blob.cstep)
    {
        const size_t bytes = input_blob.cstep * input_blob.c * input_blob.elemsize;
        err = cudaMemcpyAsync(output_blob.gpu_data, input_blob.gpu_data, bytes, cudaMemcpyDeviceToDevice, 0);
    }
    else
    {
        const size_t width_bytes = channel_size * input_blob.elemsize;
        const size_t src_pitch = input_blob.cstep * input_blob.elemsize;
        const size_t dst_pitch = output_blob.cstep * output_blob.elemsize;
        err = cudaMemcpy2DAsync(output_blob.gpu_data, dst_pitch, input_blob.gpu_data, src_pitch,
                               width_bytes, input_blob.c, cudaMemcpyDeviceToDevice, 0);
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
