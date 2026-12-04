// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dequantize_cuda.h"

#if NCNN_CUDA

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

namespace ncnn {

__device__ __forceinline__ float dequantize_value(int value, float scale, float bias)
{
    return (float)value * scale + bias;
}

template<int SCALE_MODE, int BIAS_MODE>
__global__ void dequantize_cuda_channel_kernel(const int* input, float* output, const float* scale_data, const float* bias_data, float scale_value, float bias_value, int inner_size, int channels, int in_cstep, int out_cstep)
{
    const int channel = blockIdx.y + blockIdx.z * gridDim.y;
    if (channel >= channels)
        return;

    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (index >= inner_size)
        return;

    const int* input_channel = input + (size_t)channel * in_cstep;
    float* output_channel = output + (size_t)channel * out_cstep;
    const float scale = SCALE_MODE == 1 ? scale_data[channel] : scale_value;
    const float bias = BIAS_MODE == 1 ? bias_value : BIAS_MODE == 2 ? bias_data[channel] : 0.f;

    const bool aligned = ((reinterpret_cast<uintptr_t>(input_channel + index) & 15u) == 0)
                         && ((reinterpret_cast<uintptr_t>(output_channel + index) & 15u) == 0);
    if (aligned && index + 3 < inner_size)
    {
        const int4 value = *reinterpret_cast<const int4*>(input_channel + index);
        float4 result;
        result.x = dequantize_value(value.x, scale, bias);
        result.y = dequantize_value(value.y, scale, bias);
        result.z = dequantize_value(value.z, scale, bias);
        result.w = dequantize_value(value.w, scale, bias);
        *reinterpret_cast<float4*>(output_channel + index) = result;
        return;
    }

    const int end_index = min(index + 4, inner_size);
    for (int i = index; i < end_index; i++)
    {
        output_channel[i] = dequantize_value(input_channel[i], scale, bias);
    }
}

template<int SCALE_MODE, int BIAS_MODE>
__global__ void dequantize_cuda_linear_kernel(const int* input, float* output, const float* scale_data, const float* bias_data, float scale_value, float bias_value, int inner_size, int channels, int vec_count, int in_cstep, int out_cstep)
{
    const int linear_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (linear_index >= vec_count * channels)
        return;

    const int channel = linear_index / vec_count;
    const int index = (linear_index - channel * vec_count) * 4;

    const int* input_channel = input + (size_t)channel * in_cstep;
    float* output_channel = output + (size_t)channel * out_cstep;
    const float scale = SCALE_MODE == 1 ? scale_data[channel] : scale_value;
    const float bias = BIAS_MODE == 1 ? bias_value : BIAS_MODE == 2 ? bias_data[channel] : 0.f;

    const bool aligned = ((reinterpret_cast<uintptr_t>(input_channel + index) & 15u) == 0)
                         && ((reinterpret_cast<uintptr_t>(output_channel + index) & 15u) == 0);
    if (aligned && index + 3 < inner_size)
    {
        const int4 value = *reinterpret_cast<const int4*>(input_channel + index);
        float4 result;
        result.x = dequantize_value(value.x, scale, bias);
        result.y = dequantize_value(value.y, scale, bias);
        result.z = dequantize_value(value.z, scale, bias);
        result.w = dequantize_value(value.w, scale, bias);
        *reinterpret_cast<float4*>(output_channel + index) = result;
        return;
    }

    const int end_index = min(index + 4, inner_size);
    for (int i = index; i < end_index; i++)
    {
        output_channel[i] = dequantize_value(input_channel[i], scale, bias);
    }
}

template<int SCALE_MODE, int BIAS_MODE>
__global__ void dequantize_cuda_dims2_kernel(const int* input, float* output, const float* scale_data, const float* bias_data, float scale_value, float bias_value, int inner_size, int rows)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= inner_size * rows)
        return;

    const int row = index / inner_size;
    const float scale = SCALE_MODE == 1 ? scale_data[row] : scale_value;
    const float bias = BIAS_MODE == 1 ? bias_value : BIAS_MODE == 2 ? bias_data[row] : 0.f;

    output[index] = dequantize_value(input[index], scale, bias);
}

template<int SCALE_MODE, int BIAS_MODE>
static int launch_dequantize_cuda_dims2(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_blob, float scale_value, const CudaMat& bias_blob, float bias_value, int inner_size, int rows)
{
    const float* scale_data = SCALE_MODE == 1 ? static_cast<const float*>(scale_blob.gpu_data) : nullptr;
    const float* bias_data = BIAS_MODE == 2 ? static_cast<const float*>(bias_blob.gpu_data) : nullptr;

    const int thread_count = 256;
    const int total_count = inner_size * rows;
    const int block_count = (total_count + thread_count - 1) / thread_count;
    dequantize_cuda_dims2_kernel<SCALE_MODE, BIAS_MODE><<<block_count, thread_count>>>(
        static_cast<const int*>(input_blob.gpu_data),
        static_cast<float*>(output_blob.gpu_data),
        scale_data, bias_data, scale_value, bias_value,
        inner_size, rows);

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward error: kernel launch failed: %s", cudaGetErrorString(error));
        return -1;
    }

    return 0;
}

template<int SCALE_MODE, int BIAS_MODE>
static int launch_dequantize_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_blob, float scale_value, const CudaMat& bias_blob, float bias_value, int inner_size, int channels, int in_cstep, int out_cstep)
{
    const float* scale_data = SCALE_MODE == 1 ? static_cast<const float*>(scale_blob.gpu_data) : nullptr;
    const float* bias_data = BIAS_MODE == 2 ? static_cast<const float*>(bias_blob.gpu_data) : nullptr;

    const int thread_count = 256;
    if (inner_size <= 256)
    {
        const int vec_count = (inner_size + 3) / 4;
        const int total_count = vec_count * channels;
        const int block_count = (total_count + thread_count - 1) / thread_count;
        dequantize_cuda_linear_kernel<SCALE_MODE, BIAS_MODE><<<block_count, thread_count>>>(
            static_cast<const int*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            scale_data, bias_data, scale_value, bias_value,
            inner_size, channels, vec_count, in_cstep, out_cstep);
    }
    else
    {
        const int vec_count = (inner_size + 3) / 4;
        const int block_count_x = (vec_count + thread_count - 1) / thread_count;
        const int block_count_y = std::min(channels, 65535);
        const int block_count_z = (channels + block_count_y - 1) / block_count_y;
        const dim3 grid(block_count_x, block_count_y, block_count_z);
        dequantize_cuda_channel_kernel<SCALE_MODE, BIAS_MODE><<<grid, thread_count>>>(
            static_cast<const int*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            scale_data, bias_data, scale_value, bias_value,
            inner_size, channels, in_cstep, out_cstep);
    }

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward error: kernel launch failed: %s", cudaGetErrorString(error));
        return -1;
    }

    return 0;
}

static bool dequantize_cuda_output_shape_matches(const CudaMat& output_blob, const CudaMat& input_blob)
{
    return output_blob.dims == input_blob.dims
           && output_blob.w == input_blob.w
           && output_blob.h == input_blob.h
           && output_blob.d == input_blob.d
           && output_blob.c == input_blob.c
           && output_blob.elemsize == sizeof(float)
           && output_blob.gpu_data != nullptr
           && output_blob.gpu_data != input_blob.gpu_data;
}

int dequantize_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_blob, int scale_data_size, float scale_value, const CudaMat& bias_blob, int bias_data_size, float bias_value)
{
    const int dims = input_blob.dims;
    if (dims < 1 || dims > 4)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward error: unsupported dims=%d", dims);
        return -100;
    }

    const int w = input_blob.w;
    const int h = input_blob.h;
    const int d = input_blob.d;
    const int channels = dims == 1 ? 1 : dims == 2 ? h : input_blob.c;

    size_t inner_size_64 = w;
    if (dims == 3)
        inner_size_64 = (size_t)w * h;
    if (dims == 4)
        inner_size_64 = (size_t)w * h * d;

    if (inner_size_64 > (size_t)INT_MAX)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward error: input is too large");
        return -100;
    }

    const bool valid_scale_size = scale_data_size == 1 || scale_data_size == channels;
    const bool valid_bias_size = bias_data_size == 0 || bias_data_size == 1 || bias_data_size == channels;
    if (!valid_scale_size || !valid_bias_size)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward error: invalid scale/bias size scale=%d bias=%d channels=%d", scale_data_size, bias_data_size, channels);
        return -100;
    }

    if ((scale_data_size > 1 && (scale_blob.empty() || scale_blob.gpu_data == nullptr))
            || (bias_data_size > 1 && (bias_blob.empty() || bias_blob.gpu_data == nullptr)))
    {
        NCNN_LOGE("  *  CUDA Dequantize forward error: model data is not available on CUDA");
        return -100;
    }

    if (!dequantize_cuda_output_shape_matches(output_blob, input_blob))
    {
        CudaMat output;
        if (dims == 1)
            output.create(w, sizeof(float));
        if (dims == 2)
            output.create(w, h, sizeof(float));
        if (dims == 3)
            output.create(w, h, input_blob.c, sizeof(float));
        if (dims == 4)
            output.create(w, h, d, input_blob.c, sizeof(float));

        if (output.empty() || output.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA Dequantize forward error: output allocation failed");
            return -100;
        }

        output_blob = output;
    }

    const int inner_size = (int)inner_size_64;
    const int in_cstep = dims == 2 ? w : (int)input_blob.cstep;
    const int out_cstep = dims == 2 ? w : (int)output_blob.cstep;

    if (dims == 2)
    {
        const int rows = input_blob.h;
        if (scale_data_size == 1)
        {
            if (bias_data_size == 0)
                return launch_dequantize_cuda_dims2<0, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows);
            if (bias_data_size == 1)
                return launch_dequantize_cuda_dims2<0, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows);
            return launch_dequantize_cuda_dims2<0, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows);
        }

        if (bias_data_size == 0)
            return launch_dequantize_cuda_dims2<1, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows);
        if (bias_data_size == 1)
            return launch_dequantize_cuda_dims2<1, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows);
        return launch_dequantize_cuda_dims2<1, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows);
    }

    if (scale_data_size == 1)
    {
        if (bias_data_size == 0)
            return launch_dequantize_cuda<0, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep);
        if (bias_data_size == 1)
            return launch_dequantize_cuda<0, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep);
        return launch_dequantize_cuda<0, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep);
    }

    if (bias_data_size == 0)
        return launch_dequantize_cuda<1, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep);
    if (bias_data_size == 1)
        return launch_dequantize_cuda<1, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep);
    return launch_dequantize_cuda<1, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep);
}

} // namespace ncnn

#endif // NCNN_CUDA
