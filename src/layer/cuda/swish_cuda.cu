// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swish_cuda.h"

namespace ncnn {

__device__ __forceinline__ float swish_cuda_scalar(float x)
{
    return __fdividef(x, 1.f + __expf(-x));
}

__global__ void swish_cuda_kernel(const float* input, float* output, int size)
{
    const int vector_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = vector_index * 4;

    if (index + 3 < size)
    {
        const float4 v = *reinterpret_cast<const float4*>(input + index);
        float4 r;
        r.x = swish_cuda_scalar(v.x);
        r.y = swish_cuda_scalar(v.y);
        r.z = swish_cuda_scalar(v.z);
        r.w = swish_cuda_scalar(v.w);
        *reinterpret_cast<float4*>(output + index) = r;
    }
    else
    {
        for (int i = 0; i < 4 && index + i < size; i++)
        {
            const int tail_index = index + i;
            output[tail_index] = swish_cuda_scalar(input[tail_index]);
        }
    }
}

static int swish_cuda_launch(const float* input, float* output, int size)
{
    if (size == 0)
        return 0;

    const int block_size = 256;
    const int vector_count = (size + 3) / 4;
    const int grid_size = (vector_count + block_size - 1) / block_size;

    swish_cuda_kernel<<<grid_size, block_size>>>(input, output, size);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int swish_cuda(const CudaMat& input_blob, CudaMat& output_blob)
{
    if (output_blob.empty())
        output_blob.create_like(input_blob);

    return swish_cuda_launch(static_cast<const float*>(input_blob.gpu_data),
                             static_cast<float*>(output_blob.gpu_data),
                             input_blob.total());
}

int swish_cuda_inplace(CudaMat& input_blob)
{
    float* gpu_data = static_cast<float*>(input_blob.gpu_data);
    return swish_cuda_launch(gpu_data, gpu_data, input_blob.total());
}

} // namespace ncnn
