// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "hardsigmoid_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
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

template<bool bf16>
static __global__ void hardsigmoid_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                      int input_padding, int output_padding, float alpha, float beta, float lower, float upper)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const int q = input_padding || output_padding ? i / channel_size : 0;
    const unsigned short bits = input[i + q * input_padding];
    const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    const float y = hardsigmoid_cuda_apply(x, alpha, beta, lower, upper);
    output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                          : __half_as_ushort(__float2half_rn(y));
}

int hardsigmoid_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float beta, float lower, float upper, const Option& opt)
{
    if (input_blob.elemsize != sizeof(float))
    {
        const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
        const int channel_size = input_blob.w * input_blob.h * input_blob.d;
        const int count = channel_size * input_blob.c;
        const int input_padding = (int)input_blob.cstep - channel_size;
        const int output_padding = (int)output_blob.cstep - channel_size;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        const unsigned short* src = static_cast<const unsigned short*>(input_blob.gpu_data);
        unsigned short* dst = static_cast<unsigned short*>(output_blob.gpu_data);
        if (opt.use_bf16_storage)
            hardsigmoid_16_kernel<true><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding, alpha, beta, lower, upper);
        else
            hardsigmoid_16_kernel<false><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding, alpha, beta, lower, upper);
        return hardsigmoid_check_launch(path);
    }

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
