// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "erf_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

static int erf_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Erf %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static bool erf_cuda_valid(const CudaMat& blob)
{
    return !blob.empty() && blob.gpu_data
           && blob.dims >= 1 && blob.dims <= 4
           && blob.elemsize == sizeof(float);
}

__global__ void erf_kernel(const float* input, float* output, int size)
{
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (index + 3 < size)
    {
        const float4 in = *reinterpret_cast<const float4*>(input + index);
        float4 out;
        out.x = erff(in.x);
        out.y = erff(in.y);
        out.z = erff(in.z);
        out.w = erff(in.w);
        *reinterpret_cast<float4*>(output + index) = out;
    }
    else
    {
        for (int i = 0; i < 4 && index + i < size; i++)
            output[index + i] = erff(input[index + i]);
    }
}

static int erf_cuda_launch(const float* input, float* output, int size)
{
    if (size == 0)
        return 0;

    const int block_size = 256;
    const int vector_count = (size + 3) / 4;
    const int grid_size = (vector_count + block_size - 1) / block_size;

    erf_kernel<<<grid_size, block_size>>>(input, output, size);

    return erf_check_launch(input == output ? "inplace" : "forward");
}

int erf_cuda(const CudaMat& input_blob, CudaMat& output_blob)
{
    if (!erf_cuda_valid(input_blob) || !output_blob.gpu_data || output_blob.elemsize != sizeof(float))
        return -100;

    return erf_cuda_launch(static_cast<const float*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data), input_blob.total());
}

int erf_cuda_inplace(CudaMat& input_blob)
{
    if (!erf_cuda_valid(input_blob))
        return -100;

    float* data = static_cast<float*>(input_blob.gpu_data);
    return erf_cuda_launch(data, data, input_blob.total());
}

} // namespace ncnn

#endif // NCNN_CUDA
