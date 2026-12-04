// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

namespace {

__device__ __forceinline__ float scale_cuda_apply(float value, float scale)
{
    return __fmul_rn(value, scale);
}

__device__ __forceinline__ float scale_cuda_apply_bias(float value, float scale, float bias)
{
    return __fadd_rn(__fmul_rn(value, scale), bias);
}

template<bool HasBias>
__global__ void scale_cuda_element_vector_kernel(float* data, const float* scale, const float* bias, int size)
{
    const int vector_count = (size + 3) / 4;
    const int vector_stride = blockDim.x * gridDim.x;
    for (int vector_index = blockIdx.x * blockDim.x + threadIdx.x; vector_index < vector_count; vector_index += vector_stride)
    {
        const int index = vector_index * 4;
        if (index + 3 < size)
        {
            float4 value = *reinterpret_cast<const float4*>(data + index);
            const float4 scale_value = *reinterpret_cast<const float4*>(scale + index);
            if (HasBias)
            {
                const float4 bias_value = *reinterpret_cast<const float4*>(bias + index);
                value.x = scale_cuda_apply_bias(value.x, scale_value.x, bias_value.x);
                value.y = scale_cuda_apply_bias(value.y, scale_value.y, bias_value.y);
                value.z = scale_cuda_apply_bias(value.z, scale_value.z, bias_value.z);
                value.w = scale_cuda_apply_bias(value.w, scale_value.w, bias_value.w);
            }
            else
            {
                value.x = scale_cuda_apply(value.x, scale_value.x);
                value.y = scale_cuda_apply(value.y, scale_value.y);
                value.z = scale_cuda_apply(value.z, scale_value.z);
                value.w = scale_cuda_apply(value.w, scale_value.w);
            }
            *reinterpret_cast<float4*>(data + index) = value;
        }
        else
        {
            for (int i = 0; index + i < size; i++)
            {
                const int element = index + i;
                if (HasBias)
                    data[element] = scale_cuda_apply_bias(data[element], scale[element], bias[element]);
                else
                    data[element] = scale_cuda_apply(data[element], scale[element]);
            }
        }
    }
}

template<bool HasBias>
__global__ void scale_cuda_element_scalar_kernel(float* data, const float* scale, const float* bias, int size)
{
    const int index_stride = blockDim.x * gridDim.x;
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < size; index += index_stride)
    {
        if (HasBias)
            data[index] = scale_cuda_apply_bias(data[index], scale[index], bias[index]);
        else
            data[index] = scale_cuda_apply(data[index], scale[index]);
    }
}

template<bool HasBias>
__global__ void scale_cuda_segment_vector_kernel(float* data, const float* scale, const float* bias,
                                                  int segment_size, size_t segment_stride, int blocks_per_segment)
{
    const int segment = blockIdx.x / blocks_per_segment;
    const int block_in_segment = blockIdx.x - segment * blocks_per_segment;
    const float scale_value = scale[segment];
    const float bias_value = HasBias ? bias[segment] : 0.f;
    float* segment_data = data + segment * segment_stride;

    const int vector_count = (segment_size + 3) / 4;
    const int vector_stride = blocks_per_segment * blockDim.x;
    for (int vector_index = block_in_segment * blockDim.x + threadIdx.x; vector_index < vector_count; vector_index += vector_stride)
    {
        const int index = vector_index * 4;
        if (index + 3 < segment_size)
        {
            float4 value = *reinterpret_cast<const float4*>(segment_data + index);
            if (HasBias)
            {
                value.x = scale_cuda_apply_bias(value.x, scale_value, bias_value);
                value.y = scale_cuda_apply_bias(value.y, scale_value, bias_value);
                value.z = scale_cuda_apply_bias(value.z, scale_value, bias_value);
                value.w = scale_cuda_apply_bias(value.w, scale_value, bias_value);
            }
            else
            {
                value.x = scale_cuda_apply(value.x, scale_value);
                value.y = scale_cuda_apply(value.y, scale_value);
                value.z = scale_cuda_apply(value.z, scale_value);
                value.w = scale_cuda_apply(value.w, scale_value);
            }
            *reinterpret_cast<float4*>(segment_data + index) = value;
        }
        else
        {
            for (int i = 0; index + i < segment_size; i++)
            {
                const int element = index + i;
                if (HasBias)
                    segment_data[element] = scale_cuda_apply_bias(segment_data[element], scale_value, bias_value);
                else
                    segment_data[element] = scale_cuda_apply(segment_data[element], scale_value);
            }
        }
    }
}

template<bool HasBias>
__global__ void scale_cuda_segment_scalar_kernel(float* data, const float* scale, const float* bias,
                                                  int segment_size, size_t segment_stride, int blocks_per_segment)
{
    const int segment = blockIdx.x / blocks_per_segment;
    const int block_in_segment = blockIdx.x - segment * blocks_per_segment;
    const float scale_value = scale[segment];
    const float bias_value = HasBias ? bias[segment] : 0.f;
    float* segment_data = data + segment * segment_stride;

    const int index_stride = blocks_per_segment * blockDim.x;
    for (int index = block_in_segment * blockDim.x + threadIdx.x; index < segment_size; index += index_stride)
    {
        if (HasBias)
            segment_data[index] = scale_cuda_apply_bias(segment_data[index], scale_value, bias_value);
        else
            segment_data[index] = scale_cuda_apply(segment_data[index], scale_value);
    }
}

template<bool HasBias>
int scale_cuda_launch_element(float* data, const float* scale, const float* bias, int size, bool vector_safe)
{
    if (size <= 0)
        return 0;

    const int block_size = 256;
    const int work_size = vector_safe ? (size + 3) / 4 : size;
    const int grid_size = (work_size + block_size - 1) / block_size;

    if (vector_safe)
        scale_cuda_element_vector_kernel<HasBias><<<grid_size, block_size>>>(data, scale, bias, size);
    else
        scale_cuda_element_scalar_kernel<HasBias><<<grid_size, block_size>>>(data, scale, bias, size);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

template<bool HasBias>
int scale_cuda_launch_segment(float* data, const float* scale, const float* bias,
                              int segment_count, int segment_size, size_t segment_stride, bool vector_safe)
{
    if (segment_count <= 0 || segment_size <= 0)
        return 0;

    const int block_size = 256;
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
        scale_cuda_segment_vector_kernel<HasBias><<<(int)grid_size, block_size>>>(data, scale, bias, segment_size, segment_stride, blocks_per_segment);
    else
        scale_cuda_segment_scalar_kernel<HasBias><<<(int)grid_size, block_size>>>(data, scale, bias, segment_size, segment_stride, blocks_per_segment);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

template<bool HasBias>
int scale_cuda_launch(float* data, const float* scale, const float* bias, int dims,
                      int w, int h, int d, int c, size_t cstep)
{
    const bool pointer_aligned = (reinterpret_cast<size_t>(data) & 15) == 0;

    if (dims == 1)
        return scale_cuda_launch_element<HasBias>(data, scale, bias, w, pointer_aligned);

    if (dims == 2)
        return scale_cuda_launch_segment<HasBias>(data, scale, bias, h, w, (size_t)w,
                                                  pointer_aligned && w % 4 == 0);

    if (dims == 3 || dims == 4)
        return scale_cuda_launch_segment<HasBias>(data, scale, bias, c, w * h * d, cstep,
                                                  pointer_aligned && cstep % 4 == 0);

    return -1;
}

} // namespace

int scale_cuda(CudaMat& bottom_top_blob, const CudaMat& scale_data, const CudaMat& bias_data)
{
    if (bottom_top_blob.empty() || bottom_top_blob.gpu_data == 0 || bottom_top_blob.elemsize != sizeof(float))
        return -100;
    if (bottom_top_blob.dims < 1 || bottom_top_blob.dims > 4)
        return -100;
    if (scale_data.empty() || scale_data.gpu_data == 0 || scale_data.elemsize != sizeof(float))
        return -100;

    int required_scale_count = 0;
    if (bottom_top_blob.dims == 1)
        required_scale_count = bottom_top_blob.w;
    else if (bottom_top_blob.dims == 2)
        required_scale_count = bottom_top_blob.h;
    else
        required_scale_count = bottom_top_blob.c;

    if (scale_data.total() < required_scale_count)
        return -100;

    const bool has_bias = !bias_data.empty();
    if (has_bias
            && (bias_data.gpu_data == 0 || bias_data.elemsize != sizeof(float) || bias_data.total() < required_scale_count))
    {
        return -100;
    }

    float* data = static_cast<float*>(bottom_top_blob.gpu_data);
    const float* scale = static_cast<const float*>(scale_data.gpu_data);
    const float* bias = has_bias ? static_cast<const float*>(bias_data.gpu_data) : 0;

    if (has_bias)
    {
        return scale_cuda_launch<true>(data, scale, bias, bottom_top_blob.dims,
                                       bottom_top_blob.w, bottom_top_blob.h, bottom_top_blob.d, bottom_top_blob.c,
                                       bottom_top_blob.cstep);
    }

    return scale_cuda_launch<false>(data, scale, bias, bottom_top_blob.dims,
                                    bottom_top_blob.w, bottom_top_blob.h, bottom_top_blob.d, bottom_top_blob.c,
                                    bottom_top_blob.cstep);
}

} // namespace ncnn

#endif // NCNN_CUDA
