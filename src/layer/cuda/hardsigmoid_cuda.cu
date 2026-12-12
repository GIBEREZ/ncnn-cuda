// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "hardsigmoid_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

static int hardsigmoid_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA HardSigmoid %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

__device__ __forceinline__ float hardsigmoid_cuda_apply(float value, float alpha, float beta, float lower, float upper)
{
    if (value < lower)
        return 0.f;
    if (value > upper)
        return 1.f;
    return value * alpha + beta;
}

__global__ void hardsigmoid_vector_kernel(const float* input, float* output, int number,
                                                float alpha, float beta, float lower, float upper)
{
    const int vector_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = vector_index * 4;
    if (index + 3 < number)
    {
        const float4 value = *reinterpret_cast<const float4*>(input + index);
        float4 result;
        result.x = hardsigmoid_cuda_apply(value.x, alpha, beta, lower, upper);
        result.y = hardsigmoid_cuda_apply(value.y, alpha, beta, lower, upper);
        result.z = hardsigmoid_cuda_apply(value.z, alpha, beta, lower, upper);
        result.w = hardsigmoid_cuda_apply(value.w, alpha, beta, lower, upper);
        *reinterpret_cast<float4*>(output + index) = result;
    }
    else
    {
        for (int i = 0; index + i < number; i++)
            output[index + i] = hardsigmoid_cuda_apply(input[index + i], alpha, beta, lower, upper);
    }
}

__global__ void hardsigmoid_scalar_kernel(const float* input, float* output, int number,
                                                float alpha, float beta, float lower, float upper)
{
    const int index_stride = blockDim.x * gridDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < number; index += index_stride)
        output[index] = hardsigmoid_cuda_apply(input[index], alpha, beta, lower, upper);
}

static bool hardsigmoid_cuda_pointer_aligned(const void* ptr)
{
    return (reinterpret_cast<uintptr_t>(ptr) & 15) == 0;
}

int hardsigmoid_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, float lower, float upper)
{
    const int number = input_blob.total();
    if (number <= 0)
        return 0;

    const float* input = static_cast<const float*>(input_blob.gpu_data);
    float* output = static_cast<float*>(output_blob.gpu_data);
    const int block_size = 256;

    if (hardsigmoid_cuda_pointer_aligned(input) && hardsigmoid_cuda_pointer_aligned(output))
    {
        const int vector_count = (number + 3) / 4;
        const int grid_size = (vector_count + block_size - 1) / block_size;
        hardsigmoid_vector_kernel<<<grid_size, block_size>>>(input, output, number, alpha, beta, lower, upper);
    }
    else
    {
        const int grid_size = (number + block_size - 1) / block_size;
        hardsigmoid_scalar_kernel<<<grid_size, block_size>>>(input, output, number, alpha, beta, lower, upper);
    }

    return hardsigmoid_check_launch(input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
}

} // namespace ncnn

#endif // NCNN_CUDA
