// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "prelu_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

static int prelu_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA PReLU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

__device__ __forceinline__ float prelu_cuda_apply(float value, float slope)
{
    return value < 0.f ? value * slope : value;
}

__global__ void prelu_segment_vector_kernel(const float* input, float* output, const float* slope_data, float slope_value,
                                                  int segment_size, size_t input_stride, size_t output_stride,
                                                  int blocks_per_segment)
{
    const int segment = blockIdx.x / blocks_per_segment;
    const int block_in_segment = blockIdx.x - segment * blocks_per_segment;
    const float slope = slope_data ? slope_data[segment] : slope_value;
    const float* segment_input = input + segment * input_stride;
    float* segment_output = output + segment * output_stride;

    const int vector_count = (segment_size + 3) / 4;
    const int vector_stride = blocks_per_segment * blockDim.x;
    for (int vector_index = block_in_segment * blockDim.x + threadIdx.x; vector_index < vector_count; vector_index += vector_stride)
    {
        const int index = vector_index * 4;
        if (index + 3 < segment_size)
        {
            const float4 value = *reinterpret_cast<const float4*>(segment_input + index);
            float4 result;
            result.x = prelu_cuda_apply(value.x, slope);
            result.y = prelu_cuda_apply(value.y, slope);
            result.z = prelu_cuda_apply(value.z, slope);
            result.w = prelu_cuda_apply(value.w, slope);
            *reinterpret_cast<float4*>(segment_output + index) = result;
        }
        else
        {
            for (int i = 0; index + i < segment_size; i++)
                segment_output[index + i] = prelu_cuda_apply(segment_input[index + i], slope);
        }
    }
}

__global__ void prelu_segment_scalar_kernel(const float* input, float* output, const float* slope_data, float slope_value,
                                                  int segment_size, size_t input_stride, size_t output_stride,
                                                  int blocks_per_segment)
{
    const int segment = blockIdx.x / blocks_per_segment;
    const int block_in_segment = blockIdx.x - segment * blocks_per_segment;
    const float slope = slope_data ? slope_data[segment] : slope_value;
    const float* segment_input = input + segment * input_stride;
    float* segment_output = output + segment * output_stride;

    const int index_stride = blocks_per_segment * blockDim.x;
    for (int index = block_in_segment * blockDim.x + threadIdx.x; index < segment_size; index += index_stride)
        segment_output[index] = prelu_cuda_apply(segment_input[index], slope);
}

__global__ void prelu_element_vector_kernel(const float* input, float* output, const float* slope_data, int size)
{
    const int vector_count = (size + 3) / 4;
    const int vector_stride = blockDim.x * gridDim.x;
    for (int vector_index = blockIdx.x * blockDim.x + threadIdx.x; vector_index < vector_count; vector_index += vector_stride)
    {
        const int index = vector_index * 4;
        if (index + 3 < size)
        {
            const float4 value = *reinterpret_cast<const float4*>(input + index);
            float4 result;
            result.x = prelu_cuda_apply(value.x, slope_data[index]);
            result.y = prelu_cuda_apply(value.y, slope_data[index + 1]);
            result.z = prelu_cuda_apply(value.z, slope_data[index + 2]);
            result.w = prelu_cuda_apply(value.w, slope_data[index + 3]);
            *reinterpret_cast<float4*>(output + index) = result;
        }
        else
        {
            for (int i = 0; index + i < size; i++)
                output[index + i] = prelu_cuda_apply(input[index + i], slope_data[index + i]);
        }
    }
}

__global__ void prelu_element_scalar_kernel(const float* input, float* output, const float* slope_data, int size)
{
    const int index_stride = blockDim.x * gridDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < size; index += index_stride)
        output[index] = prelu_cuda_apply(input[index], slope_data[index]);
}

static bool prelu_cuda_pointer_aligned(const void* ptr)
{
    return (reinterpret_cast<size_t>(ptr) & 15) == 0;
}

static int prelu_cuda_launch_segment_kernel(const float* input, float* output, const float* slope_data, float slope_value,
                                             int segment_count, int segment_size, size_t input_stride, size_t output_stride)
{
    if (segment_count <= 0 || segment_size <= 0)
        return 0;

    const int block_size = 256;
    const bool vector_safe = prelu_cuda_pointer_aligned(input) && prelu_cuda_pointer_aligned(output)
                             && (segment_count == 1 || (input_stride % 4 == 0 && output_stride % 4 == 0));
    const int work_size = vector_safe ? (segment_size + 3) / 4 : segment_size;
    int blocks_per_segment = (work_size + block_size - 1) / block_size;
    if (blocks_per_segment <= 0)
        blocks_per_segment = 1;
    if (blocks_per_segment > 1024)
        blocks_per_segment = 1024;

    const long long grid_size = (long long)blocks_per_segment * segment_count;
    if (grid_size > 2147483647LL)
        return -1;

    if (vector_safe)
    {
        prelu_segment_vector_kernel<<<(int)grid_size, block_size>>>(
            input, output, slope_data, slope_value, segment_size, input_stride, output_stride, blocks_per_segment);
    }
    else
    {
        prelu_segment_scalar_kernel<<<(int)grid_size, block_size>>>(
            input, output, slope_data, slope_value, segment_size, input_stride, output_stride, blocks_per_segment);
    }

    return prelu_check_launch(input == output ? "inplace" : "forward");
}

static int prelu_cuda_launch_element_kernel(const float* input, float* output, const float* slope_data, int size)
{
    if (size <= 0)
        return 0;

    const int block_size = 256;
    const bool vector_safe = prelu_cuda_pointer_aligned(input) && prelu_cuda_pointer_aligned(output);
    const int work_size = vector_safe ? (size + 3) / 4 : size;
    const int grid_size = (work_size + block_size - 1) / block_size;

    if (vector_safe)
        prelu_element_vector_kernel<<<grid_size, block_size>>>(input, output, slope_data, size);
    else
        prelu_element_scalar_kernel<<<grid_size, block_size>>>(input, output, slope_data, size);

    return prelu_check_launch(input == output ? "inplace" : "forward");
}

static bool prelu_cuda_output_shape_matches(const CudaMat& input_blob, const CudaMat& output_blob)
{
    if (output_blob.dims != input_blob.dims
            || output_blob.w != input_blob.w
            || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d
            || output_blob.c != input_blob.c
            || output_blob.elemsize != input_blob.elemsize)
        return false;

    if (input_blob.dims == 1)
        return input_blob.cstep >= (size_t)input_blob.w && output_blob.cstep >= (size_t)output_blob.w;
    if (input_blob.dims == 2)
        return input_blob.cstep >= (size_t)input_blob.w * input_blob.h
               && output_blob.cstep >= (size_t)output_blob.w * output_blob.h;
    if (input_blob.dims == 3 || input_blob.dims == 4)
    {
        const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
        return input_blob.cstep >= channel_size && output_blob.cstep >= channel_size;
    }

    return false;
}

int prelu_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& slope_data, int num_slope, float slope_value)
{
    if (input_blob.empty() || input_blob.gpu_data == 0)
        return -100;
    if (input_blob.elemsize != 4)
        return -100;

    if (output_blob.empty())
        output_blob.create_like(input_blob);
    if (output_blob.empty() || output_blob.gpu_data == 0)
        return -100;
    if (!prelu_cuda_output_shape_matches(input_blob, output_blob))
        return -100;

    const float* slope_ptr = 0;
    if (num_slope > 1)
    {
        int required_slope_count = 0;
        if (input_blob.dims == 1)
            required_slope_count = input_blob.w;
        else if (input_blob.dims == 2)
            required_slope_count = input_blob.h;
        else
            required_slope_count = input_blob.c;

        if (slope_data.empty() || slope_data.gpu_data == 0 || slope_data.total() < required_slope_count)
            return -100;
        slope_ptr = static_cast<const float*>(slope_data.gpu_data);
    }

    const float* input = static_cast<const float*>(input_blob.gpu_data);
    float* output = static_cast<float*>(output_blob.gpu_data);

    if (input_blob.dims == 1)
    {
        if (num_slope > 1)
            return prelu_cuda_launch_element_kernel(input, output, slope_ptr, input_blob.w);

        return prelu_cuda_launch_segment_kernel(input, output, 0, slope_value, 1, input_blob.w, input_blob.w, output_blob.w);
    }

    if (input_blob.dims == 2)
    {
        if (num_slope > 1)
            return prelu_cuda_launch_segment_kernel(input, output, slope_ptr, slope_value, input_blob.h, input_blob.w, input_blob.w, output_blob.w);

        const int size = input_blob.w * input_blob.h;
        return prelu_cuda_launch_segment_kernel(input, output, 0, slope_value, 1, size, size, size);
    }

    if (input_blob.dims == 3 || input_blob.dims == 4)
    {
        const int size = input_blob.w * input_blob.h * input_blob.d;
        return prelu_cuda_launch_segment_kernel(input, output, slope_ptr, slope_value, input_blob.c, size, input_blob.cstep, output_blob.cstep);
    }

    return -100;
}

} // namespace ncnn

#endif // NCNN_CUDA
