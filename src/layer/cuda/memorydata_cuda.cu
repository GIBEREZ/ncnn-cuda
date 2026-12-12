// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata_cuda.h"

#if NCNN_CUDA
#include <cuda_runtime.h>

namespace ncnn {

static bool memorydata_cuda_same_shape(const CudaMat& a, const CudaMat& b)
{
    return a.dims == b.dims
           && a.w == b.w
           && a.h == b.h
           && a.d == b.d
           && a.c == b.c
           && a.elemsize == b.elemsize
           && a.cstep == b.cstep;
}

int memorydata_cuda_upload(const Mat& data, CudaMat& data_gpu)
{
    data_gpu.release();
    data_gpu.create_like(data);
    if (data_gpu.empty() || data_gpu.gpu_data == 0)
    {
        return -100;
    }

    // A mapped model may end immediately after the last logical element.
    const size_t width = (size_t)data.w * data.h * data.d * data.elemsize;
    cudaError_t err = cudaMemcpy2DAsync(data_gpu.gpu_data, data_gpu.cstep * data.elemsize,
                                       data.data, data.cstep * data.elemsize, width, data.c, cudaMemcpyHostToDevice, 0);
    if (err != cudaSuccess)
    {
        data_gpu.release();
        return -1;
    }

    err = cudaStreamSynchronize(0);
    if (err != cudaSuccess)
    {
        data_gpu.release();
        return -1;
    }

    return 0;
}

// Small constants fit in a few thread blocks. Keep these copies on the compute stream.
static __global__ void memorydata_copy_small_kernel(const uint4* src, uint4* dst, unsigned count)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = src[i];
}

int memorydata_cuda(const CudaMat& data_gpu, CudaMat& output_blob)
{
    if (data_gpu.empty() || data_gpu.gpu_data == 0)
    {
        return -100;
    }

    const bool reuse_output = !output_blob.empty()
                              && output_blob.gpu_data != data_gpu.gpu_data
                              && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1
                              && memorydata_cuda_same_shape(output_blob, data_gpu);

    if (!reuse_output)
    {
        output_blob.release();
        output_blob.create_like(data_gpu);
        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            return -100;
        }
    }

    const size_t bytes = (size_t)data_gpu.total() * data_gpu.elemsize;
    cudaError_t err;
    if (bytes <= 64 * 1024 && bytes % sizeof(uint4) == 0
        && ((reinterpret_cast<uintptr_t>(output_blob.gpu_data) | reinterpret_cast<uintptr_t>(data_gpu.gpu_data)) % alignof(uint4)) == 0)
    {
        const unsigned count = (unsigned)(bytes / sizeof(uint4));
        memorydata_copy_small_kernel<<<(count + 127) / 128, 128>>>((const uint4*)data_gpu.gpu_data, (uint4*)output_blob.gpu_data, count);
        err = cudaGetLastError();
    }
    else
    {
        err = cudaMemcpyAsync(output_blob.gpu_data, data_gpu.gpu_data, bytes, cudaMemcpyDeviceToDevice, 0);
    }
    if (err != cudaSuccess)
    {
        return -1;
    }

    return 0;
}

} // namespace ncnn
#endif // NCNN_CUDA
