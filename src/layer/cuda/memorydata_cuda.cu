// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata_cuda.h"

#include <cuda_runtime_api.h>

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

    const size_t bytes = (size_t)data.total() * data.elemsize;
    cudaError_t err = cudaMemcpyAsync(data_gpu.gpu_data, data.data, bytes, cudaMemcpyHostToDevice, 0);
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

int memorydata_cuda_forward(const CudaMat& data_gpu, CudaMat& output_blob)
{
    if (data_gpu.empty() || data_gpu.gpu_data == 0)
    {
        return -100;
    }

    const bool reuse_output = !output_blob.empty()
                              && output_blob.gpu_data != data_gpu.gpu_data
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
    cudaError_t err = cudaMemcpyAsync(output_blob.gpu_data, data_gpu.gpu_data, bytes, cudaMemcpyDeviceToDevice, 0);
    if (err != cudaSuccess)
    {
        return -1;
    }

    return 0;
}

} // namespace ncnn
