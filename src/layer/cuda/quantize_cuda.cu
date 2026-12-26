// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "quantize_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

static int quantize_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Quantize forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

__device__ __forceinline__ signed char quantize_cuda_round(float value)
{
    int quantized = static_cast<int>(roundf(value));
    if (quantized > 127)
        quantized = 127;
    if (quantized < -127)
        quantized = -127;
    return static_cast<signed char>(quantized);
}

__global__ void quantize_channel_kernel(const float* input, signed char* output, const float* scale_data, float scale_value,
                                              int channel_size, size_t input_stride, size_t output_stride, int blocks_per_channel,
                                              bool vector_aligned)
{
    const int channel = blockIdx.x / blocks_per_channel;
    const int block_in_channel = blockIdx.x - channel * blocks_per_channel;
    const float scale = scale_data ? scale_data[channel] : scale_value;
    const float* channel_input = input + channel * input_stride;
    signed char* channel_output = output + channel * output_stride;

    const int vector_stride = blocks_per_channel * blockDim.x;
    const int vector_count = channel_size / 4;
    if (vector_aligned)
    {
        for (int vector_index = block_in_channel * blockDim.x + threadIdx.x; vector_index < vector_count; vector_index += vector_stride)
        {
            const int index = vector_index * 4;
            const float4 value = *reinterpret_cast<const float4*>(channel_input + index);
            char4 result;
            result.x = quantize_cuda_round(value.x * scale);
            result.y = quantize_cuda_round(value.y * scale);
            result.z = quantize_cuda_round(value.z * scale);
            result.w = quantize_cuda_round(value.w * scale);
            *reinterpret_cast<char4*>(channel_output + index) = result;
        }
    }
    else
    {
        const int index_stride = blocks_per_channel * blockDim.x;
        for (int index = block_in_channel * blockDim.x + threadIdx.x; index < channel_size; index += index_stride)
            channel_output[index] = quantize_cuda_round(channel_input[index] * scale);
    }

    if (vector_aligned && block_in_channel == 0 && threadIdx.x == 0)
    {
        for (int index = vector_count * 4; index < channel_size; index++)
            channel_output[index] = quantize_cuda_round(channel_input[index] * scale);
    }
}

static bool quantize_cuda_layout_valid(const CudaMat& input_blob, const CudaMat& output_blob)
{
    if (output_blob.dims != input_blob.dims
            || output_blob.w != input_blob.w
            || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d
            || output_blob.c != input_blob.c
            || output_blob.elemsize != 1u)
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

template<bool BF16>
__global__ static void quantize_storage_kernel(const unsigned short* input, signed char* output, const float* scales, float scale,
                                               int count, int size, size_t input_stride, size_t output_stride)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const int q = i / size;
    const int offset = i - q * size;
    const unsigned short bits = input[q * input_stride + offset];
    const float x = BF16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    output[q * output_stride + offset] = quantize_cuda_round(x * (scales ? scales[q] : scale));
}

static int quantize_cuda_launch(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_data, int scale_data_size, float scale_value, bool bf16, cudaStream_t stream)
{
    const float* scale_ptr = 0;
    if (scale_data_size > 1)
        scale_ptr = static_cast<const float*>(scale_data.gpu_data);

    int channel_count = 1;
    int channel_size = input_blob.w;
    size_t input_stride = input_blob.w;
    size_t output_stride = output_blob.w;

    if (input_blob.dims == 2)
    {
        channel_count = input_blob.h;
        channel_size = input_blob.w;
        input_stride = (size_t)input_blob.w;
        output_stride = (size_t)output_blob.w;
    }
    if (input_blob.dims == 3 || input_blob.dims == 4)
    {
        channel_count = input_blob.c;
        channel_size = input_blob.w * input_blob.h * input_blob.d;
        input_stride = input_blob.cstep;
        output_stride = output_blob.cstep;
    }

    if (channel_count <= 0 || channel_size <= 0)
        return 0;

    if (input_blob.elemsize == 2u)
    {
        const int count = channel_size * channel_count;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        signed char* output = static_cast<signed char*>(output_blob.gpu_data);
        const unsigned short* input = static_cast<const unsigned short*>(input_blob.gpu_data);
        if (bf16)
            quantize_storage_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, scale_ptr, scale_value, count, channel_size, input_stride, output_stride);
        else
            quantize_storage_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, scale_ptr, scale_value, count, channel_size, input_stride, output_stride);
        return quantize_check_launch();
    }

    const int threads_per_block = 256;
    const bool vector_aligned = input_blob.dims != 2 || input_blob.w % 4 == 0;
    const int vector_count = (channel_size + 3) / 4;
    int blocks_per_channel = (vector_count + threads_per_block - 1) / threads_per_block;
    if (blocks_per_channel <= 0)
        blocks_per_channel = 1;
    if (blocks_per_channel > 1024)
        blocks_per_channel = 1024;

    const long long blocks_per_grid = (long long)blocks_per_channel * channel_count;
    if (blocks_per_grid > 2147483647LL)
        return -1;

    quantize_channel_kernel<<<(int)blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const float*>(input_blob.gpu_data),
        static_cast<signed char*>(output_blob.gpu_data),
        scale_ptr,
        scale_value,
        channel_size,
        input_stride,
        output_stride,
        blocks_per_channel,
        vector_aligned);

    return quantize_check_launch();
}

int quantize_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& scale_data, int scale_data_size, float scale_value, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Quantize forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blob.empty() || output_blob.empty() || input_blob.gpu_data == 0 || output_blob.gpu_data == 0)
        return -100;
    if ((input_blob.elemsize != sizeof(float) && input_blob.elemsize != 2u) || output_blob.elemsize != 1u)
        return -100;
    if (!quantize_cuda_layout_valid(input_blob, output_blob))
        return -100;
    if (scale_data_size < 1)
        return -100;
    if (scale_data_size > 1 && (scale_data.empty() || scale_data.gpu_data == 0))
        return -100;

    return quantize_cuda_launch(input_blob, output_blob, scale_data, scale_data_size, scale_value, opt.use_bf16_storage, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
