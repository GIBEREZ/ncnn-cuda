// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cuda_runtime.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct ScaleStorage16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    __device__ void operator=(float value)
    {
        bits = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
    }
};

static int scale_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Scale inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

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
__global__ void scale_element_vector_kernel(float* data, const float* scale, const float* bias, int size)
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
__global__ void scale_element_scalar_kernel(float* data, const float* scale, const float* bias, int size)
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
__global__ void scale_segment_vector_kernel(float* data, const float* scale, const float* bias,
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
__global__ void scale_segment_scalar_kernel(float* data, const float* scale, const float* bias,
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
        scale_element_vector_kernel<HasBias><<<grid_size, block_size>>>(data, scale, bias, size);
    else
        scale_element_scalar_kernel<HasBias><<<grid_size, block_size>>>(data, scale, bias, size);

    return scale_check_launch();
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
        scale_segment_vector_kernel<HasBias><<<(int)grid_size, block_size>>>(data, scale, bias, segment_size, segment_stride, blocks_per_segment);
    else
        scale_segment_scalar_kernel<HasBias><<<(int)grid_size, block_size>>>(data, scale, bias, segment_size, segment_stride, blocks_per_segment);

    return scale_check_launch();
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

template<typename T>
__global__ static void scale_inplace_storage_kernel(T* data, const float* scale, const T* dynamic_scale, const float* bias,
                                                    int count, int size, size_t stride)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int q = i / size;
    const size_t offset = q * stride + (i - q * size);
    const float factor = dynamic_scale ? (float)dynamic_scale[q] : scale[q];
    const float x = data[offset];
    data[offset] = bias ? scale_cuda_apply_bias(x, factor, bias[q]) : scale_cuda_apply(x, factor);
}

template<typename T>
static int scale_launch_storage(CudaMat& input, const CudaMat& scales, const float* bias, int channels)
{
    const int size = input.dims == 1 ? 1 : input.dims == 2 ? input.w : input.w * input.h * input.d;
    const size_t stride = input.dims <= 2 ? size : input.cstep;
    const int count = size * channels;
    const float* scale = scales.elemsize == 4u ? static_cast<const float*>(scales.gpu_data) : nullptr;
    const T* dynamic_scale = scale ? nullptr : static_cast<const T*>(scales.gpu_data);
    const int threads_per_block = 256;
    const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
    scale_inplace_storage_kernel<<<blocks_per_grid, threads_per_block>>>(static_cast<T*>(input.gpu_data), scale, dynamic_scale, bias, count, size, stride);
    return scale_check_launch();
}

int scale_cuda_inplace(CudaMat& input_blob, const CudaMat& scale_data, const CudaMat& bias_data, const Option& opt)
{
    if (input_blob.empty() || input_blob.gpu_data == 0 || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        return -100;
    if (input_blob.dims < 1 || input_blob.dims > 4)
        return -100;
    if (scale_data.empty() || scale_data.gpu_data == 0 || (scale_data.elemsize != sizeof(float) && scale_data.elemsize != input_blob.elemsize))
        return -100;

    int required_scale_count = 0;
    if (input_blob.dims == 1)
        required_scale_count = input_blob.w;
    else if (input_blob.dims == 2)
        required_scale_count = input_blob.h;
    else
        required_scale_count = input_blob.c;

    if (scale_data.total() < required_scale_count)
        return -100;

    const bool has_bias = !bias_data.empty();
    if (has_bias
            && (bias_data.gpu_data == 0 || bias_data.elemsize != sizeof(float) || bias_data.total() < required_scale_count))
    {
        return -100;
    }

    float* data = static_cast<float*>(input_blob.gpu_data);
    const float* scale = static_cast<const float*>(scale_data.gpu_data);
    const float* bias = has_bias ? static_cast<const float*>(bias_data.gpu_data) : 0;

    if (input_blob.elemsize == 2u)
    {
        if (opt.use_bf16_storage)
            return scale_launch_storage<ScaleStorage16<true>>(input_blob, scale_data, bias, required_scale_count);
        return scale_launch_storage<ScaleStorage16<false>>(input_blob, scale_data, bias, required_scale_count);
    }

    if (has_bias)
    {
        return scale_cuda_launch<true>(data, scale, bias, input_blob.dims,
                                       input_blob.w, input_blob.h, input_blob.d, input_blob.c,
                                       input_blob.cstep);
    }

    return scale_cuda_launch<false>(data, scale, bias, input_blob.dims,
                                    input_blob.w, input_blob.h, input_blob.d, input_blob.c,
                                    input_blob.cstep);
}

} // namespace ncnn

#endif // NCNN_CUDA
