// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dequantize_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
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
__global__ void dequantize_channel_kernel(const int* input, float* output, const float* scale_data, const float* bias_data, float scale_value, float bias_value, int inner_size, int channels, int in_cstep, int out_cstep)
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
__global__ void dequantize_linear_kernel(const int* input, float* output, const float* scale_data, const float* bias_data, float scale_value, float bias_value, int inner_size, int channels, int vec_count, int in_cstep, int out_cstep)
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
__global__ void dequantize_dims2_kernel(const int* input, float* output, const float* scale_data, const float* bias_data, float scale_value, float bias_value, int inner_size, int rows)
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
static int launch_dequantize_cuda_dims2(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_blob, float scale_value, const CudaMat& bias_blob, float bias_value, int inner_size, int rows, cudaStream_t stream)
{
    const float* scale_data = SCALE_MODE == 1 ? static_cast<const float*>(scale_blob.gpu_data) : nullptr;
    const float* bias_data = BIAS_MODE == 2 ? static_cast<const float*>(bias_blob.gpu_data) : nullptr;

    const int threads_per_block = 256;
    const int total_count = inner_size * rows;
    const int blocks_per_grid = (total_count + threads_per_block - 1) / threads_per_block;
    dequantize_dims2_kernel<SCALE_MODE, BIAS_MODE><<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const int*>(input_blob.gpu_data),
        static_cast<float*>(output_blob.gpu_data),
        scale_data, bias_data, scale_value, bias_value,
        inner_size, rows);

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward failed  kernel launch failed  %s", cudaGetErrorString(error));
        return -1;
    }

    return 0;
}

template<int SCALE_MODE, int BIAS_MODE>
static int launch_dequantize_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_blob, float scale_value, const CudaMat& bias_blob, float bias_value, int inner_size, int channels, int in_cstep, int out_cstep, cudaStream_t stream)
{
    const float* scale_data = SCALE_MODE == 1 ? static_cast<const float*>(scale_blob.gpu_data) : nullptr;
    const float* bias_data = BIAS_MODE == 2 ? static_cast<const float*>(bias_blob.gpu_data) : nullptr;

    const int threads_per_block = 256;
    if (inner_size <= 256)
    {
        const int vec_count = (inner_size + 3) / 4;
        const int total_count = vec_count * channels;
        const int blocks_per_grid = (total_count + threads_per_block - 1) / threads_per_block;
        dequantize_linear_kernel<SCALE_MODE, BIAS_MODE><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const int*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            scale_data, bias_data, scale_value, bias_value,
            inner_size, channels, vec_count, in_cstep, out_cstep);
    }
    else
    {
        const int vec_count = (inner_size + 3) / 4;
        const int block_count_x = (vec_count + threads_per_block - 1) / threads_per_block;
        const int block_count_y = std::min(channels, 65535);
        const int block_count_z = (channels + block_count_y - 1) / block_count_y;
        const dim3 blocks_per_grid(block_count_x, block_count_y, block_count_z);
        dequantize_channel_kernel<SCALE_MODE, BIAS_MODE><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const int*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            scale_data, bias_data, scale_value, bias_value,
            inner_size, channels, in_cstep, out_cstep);
    }

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward failed  kernel launch failed  %s", cudaGetErrorString(error));
        return -1;
    }

    return 0;
}

template<bool BF16>
__global__ static void dequantize_storage_kernel(const int* input, unsigned short* output, const float* scales, const float* offsets,
                                                 float scale, float bias, int count, int size, int in_stride, int out_stride)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    const int q = i / size;
    const int offset = i - q * size;
    const float value = dequantize_value(input[q * in_stride + offset], scales ? scales[q] : scale, offsets ? offsets[q] : bias);
    // Match ncnn::float32_to_bfloat16 rounding for halfway values.
    output[q * out_stride + offset] = BF16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16)
                                          : __half_as_ushort(__float2half_rn(value));
}

int dequantize_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_blob, int scale_data_size, float scale_value, const CudaMat& bias_blob, int bias_data_size, float bias_value, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    const int dims = input_blob.dims;
    if (dims < 1 || dims > 4)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward failed  unsupported dims=%d", dims);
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
        NCNN_LOGE("  *  CUDA Dequantize forward failed  input is too large");
        return -100;
    }

    const bool valid_scale_size = scale_data_size == 1 || scale_data_size == channels;
    const bool valid_bias_size = bias_data_size == 0 || bias_data_size == 1 || bias_data_size == channels;
    if (!valid_scale_size || !valid_bias_size)
    {
        NCNN_LOGE("  *  CUDA Dequantize forward failed  invalid scale/bias size scale=%d bias=%d channels=%d", scale_data_size, bias_data_size, channels);
        return -100;
    }

    if ((scale_data_size > 1 && (scale_blob.empty() || scale_blob.gpu_data == nullptr))
            || (bias_data_size > 1 && (bias_blob.empty() || bias_blob.gpu_data == nullptr)))
    {
        NCNN_LOGE("  *  CUDA Dequantize forward failed  model data is not available on CUDA");
        return -100;
    }

    const int inner_size = (int)inner_size_64;
    const int in_cstep = dims == 2 ? w : (int)input_blob.cstep;
    const int out_cstep = dims == 2 ? w : (int)output_blob.cstep;

    if (output_blob.elemsize == 2u)
    {
        const int count = inner_size * channels;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        const int* input = static_cast<const int*>(input_blob.gpu_data);
        const float* scales = scale_data_size > 1 ? static_cast<const float*>(scale_blob.gpu_data) : nullptr;
        const float* offsets = bias_data_size > 1 ? static_cast<const float*>(bias_blob.gpu_data) : nullptr;
        unsigned short* output = static_cast<unsigned short*>(output_blob.gpu_data);
        if (opt.use_bf16_storage)
            dequantize_storage_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, scales, offsets, scale_value, bias_value, count, inner_size, in_cstep, out_cstep);
        else
            dequantize_storage_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, scales, offsets, scale_value, bias_value, count, inner_size, in_cstep, out_cstep);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Dequantize forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    if (dims == 2)
    {
        const int rows = input_blob.h;
        if (scale_data_size == 1)
        {
            if (bias_data_size == 0)
                return launch_dequantize_cuda_dims2<0, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows, stream);
            if (bias_data_size == 1)
                return launch_dequantize_cuda_dims2<0, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows, stream);
            return launch_dequantize_cuda_dims2<0, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows, stream);
        }

        if (bias_data_size == 0)
            return launch_dequantize_cuda_dims2<1, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows, stream);
        if (bias_data_size == 1)
            return launch_dequantize_cuda_dims2<1, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows, stream);
        return launch_dequantize_cuda_dims2<1, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, rows, stream);
    }

    if (scale_data_size == 1)
    {
        if (bias_data_size == 0)
            return launch_dequantize_cuda<0, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep, stream);
        if (bias_data_size == 1)
            return launch_dequantize_cuda<0, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep, stream);
        return launch_dequantize_cuda<0, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep, stream);
    }

    if (bias_data_size == 0)
        return launch_dequantize_cuda<1, 0>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep, stream);
    if (bias_data_size == 1)
        return launch_dequantize_cuda<1, 1>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep, stream);
    return launch_dequantize_cuda<1, 2>(input_blob, output_blob, scale_blob, scale_value, bias_blob, bias_value, inner_size, channels, in_cstep, out_cstep, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
