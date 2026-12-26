// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "requantize_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

template<int ActivationType>
static __device__ __forceinline__ float requantize_cuda_activate(float value, float activation_param0, float activation_param1)
{
    if (ActivationType == 1)
    {
        return fmaxf(value, 0.f);
    }
    if (ActivationType == 2)
    {
        return value > 0.f ? value : __fmul_rn(value, activation_param0);
    }
    if (ActivationType == 3)
    {
        if (value < activation_param0)
            value = activation_param0;
        if (value > activation_param1)
            value = activation_param1;
        return value;
    }
    if (ActivationType == 4)
    {
        const float upper = 88.3762626647949f;
        const float lower = -88.3762626647949f;
        value = upper < value ? upper : value;
        value = value < lower ? lower : value;
        return 1.f / (1.f + expf(-value));
    }
    if (ActivationType == 5)
    {
        return __fmul_rn(value, tanhf(logf(expf(value) + 1.f)));
    }
    if (ActivationType == 6)
    {
        const float lower = -activation_param1 / activation_param0;
        const float upper = 1.f / activation_param0 + lower;
        if (value < lower)
            return 0.f;
        if (value > upper)
            return value;

        const float t = __fadd_rn(__fmul_rn(value, activation_param0), activation_param1);
        return __fmul_rn(value, t);
    }

    return value;
}

template<int ActivationType>
static __device__ __forceinline__ signed char requantize_cuda_quantize(float value, float scale_in, float bias, float scale_out,
                                                                        float activation_param0, float activation_param1)
{
    value = __fadd_rn(__fmul_rn(value, scale_in), bias);
    value = requantize_cuda_activate<ActivationType>(value, activation_param0, activation_param1);
    value = __fmul_rn(value, scale_out);

    int result = static_cast<int>(roundf(value));
    if (result > 127)
        result = 127;
    if (result < -127)
        result = -127;
    return static_cast<signed char>(result);
}

template<int ActivationType>
static __global__ void requantize_vector_kernel(const int* input, signed char* output,
                                                      const float* scale_in_data, const float* scale_out_data, const float* bias_data,
                                                      int scale_in_data_size, int scale_out_data_size, int bias_data_size,
                                                      float scale_in_value, float scale_out_value, float bias_value,
                                                      float activation_param0, float activation_param1,
                                                      int segment_size, size_t input_stride, size_t output_stride,
                                                      int blocks_per_segment)
{
    const int segment = blockIdx.x;
    const float scale_in = scale_in_data_size == 1 ? scale_in_value : scale_in_data[segment];
    const float scale_out = scale_out_data_size == 1 ? scale_out_value : scale_out_data[segment];
    const float bias = bias_data_size == 0 ? 0.f : bias_data_size == 1 ? bias_value : bias_data[segment];

    const int* segment_input = input + (size_t)segment * input_stride;
    signed char* segment_output = output + (size_t)segment * output_stride;
    const int vector_count = (segment_size + 3) / 4;
    const int vector_stride = blocks_per_segment * blockDim.x;

    for (int vector_index = blockIdx.y * blockDim.x + threadIdx.x; vector_index < vector_count; vector_index += vector_stride)
    {
        const int index = vector_index * 4;
        if (index + 3 < segment_size)
        {
            const int4 values = *reinterpret_cast<const int4*>(segment_input + index);
            uchar4 results;
            results.x = (unsigned char)requantize_cuda_quantize<ActivationType>(values.x, scale_in, bias, scale_out, activation_param0, activation_param1);
            results.y = (unsigned char)requantize_cuda_quantize<ActivationType>(values.y, scale_in, bias, scale_out, activation_param0, activation_param1);
            results.z = (unsigned char)requantize_cuda_quantize<ActivationType>(values.z, scale_in, bias, scale_out, activation_param0, activation_param1);
            results.w = (unsigned char)requantize_cuda_quantize<ActivationType>(values.w, scale_in, bias, scale_out, activation_param0, activation_param1);
            *reinterpret_cast<uchar4*>(segment_output + index) = results;
        }
        else
        {
            for (int i = 0; index + i < segment_size; i++)
            {
                segment_output[index + i] = requantize_cuda_quantize<ActivationType>(segment_input[index + i], scale_in, bias, scale_out, activation_param0, activation_param1);
            }
        }
    }
}

template<int ActivationType>
static __global__ void requantize_scalar_kernel(const int* input, signed char* output,
                                                      const float* scale_in_data, const float* scale_out_data, const float* bias_data,
                                                      int scale_in_data_size, int scale_out_data_size, int bias_data_size,
                                                      float scale_in_value, float scale_out_value, float bias_value,
                                                      float activation_param0, float activation_param1,
                                                      int segment_size, size_t input_stride, size_t output_stride,
                                                      int blocks_per_segment)
{
    const int segment = blockIdx.x;
    const float scale_in = scale_in_data_size == 1 ? scale_in_value : scale_in_data[segment];
    const float scale_out = scale_out_data_size == 1 ? scale_out_value : scale_out_data[segment];
    const float bias = bias_data_size == 0 ? 0.f : bias_data_size == 1 ? bias_value : bias_data[segment];

    const int* segment_input = input + (size_t)segment * input_stride;
    signed char* segment_output = output + (size_t)segment * output_stride;
    const int index_stride = blocks_per_segment * blockDim.x;

    for (int index = blockIdx.y * blockDim.x + threadIdx.x; index < segment_size; index += index_stride)
    {
        segment_output[index] = requantize_cuda_quantize<ActivationType>(segment_input[index], scale_in, bias, scale_out, activation_param0, activation_param1);
    }
}

template<int ActivationType>
static int requantize_cuda_launch(const int* input, signed char* output,
                                  const float* scale_in_data, const float* scale_out_data, const float* bias_data,
                                  int scale_in_data_size, int scale_out_data_size, int bias_data_size,
                                  float scale_in_value, float scale_out_value, float bias_value,
                                  float activation_param0, float activation_param1,
                                  int segment_count, int segment_size, size_t input_stride, size_t output_stride,
                                  bool vector_safe, cudaStream_t stream)
{
    const int block_size = 256;
    const int work_size = vector_safe ? (segment_size + 3) / 4 : segment_size;
    int blocks_per_segment = (work_size + block_size - 1) / block_size;
    if (blocks_per_segment <= 0)
        blocks_per_segment = 1;
    if (blocks_per_segment > 4096)
        blocks_per_segment = 4096;

    const dim3 grid(segment_count, blocks_per_segment, 1);
    if (vector_safe)
    {
        requantize_vector_kernel<ActivationType><<<grid, block_size, 0, stream>>>(
            input, output, scale_in_data, scale_out_data, bias_data,
            scale_in_data_size, scale_out_data_size, bias_data_size,
            scale_in_value, scale_out_value, bias_value,
            activation_param0, activation_param1,
            segment_size, input_stride, output_stride, blocks_per_segment);
    }
    else
    {
        requantize_scalar_kernel<ActivationType><<<grid, block_size, 0, stream>>>(
            input, output, scale_in_data, scale_out_data, bias_data,
            scale_in_data_size, scale_out_data_size, bias_data_size,
            scale_in_value, scale_out_value, bias_value,
            activation_param0, activation_param1,
            segment_size, input_stride, output_stride, blocks_per_segment);
    }

    const cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Requantize forward failed  kernel launch failed  %s", cudaGetErrorString(launch_error));
        return -1;
    }
    return 0;
}

int requantize_cuda(const CudaMat& input_blob, CudaMat& output_blob,
                    const CudaMat& scale_in_data, const CudaMat& scale_out_data, const CudaMat& bias_data,
                    int scale_in_data_size, int scale_out_data_size, int bias_data_size,
                    float scale_in_value, float scale_out_value, float bias_value,
                    int activation_type, float activation_param0, float activation_param1,
                    int segment_count, int segment_size, size_t input_stride, size_t output_stride, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Requantize forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blob.empty() || input_blob.gpu_data == 0 || input_blob.elemsize != 4u)
        return -100;
    if (output_blob.empty() || output_blob.gpu_data == 0 || output_blob.elemsize != 1u)
        return -100;
    if (segment_count <= 0 || segment_size <= 0 || input_stride <= 0 || output_stride <= 0)
        return -100;

    const int* input = static_cast<const int*>(input_blob.gpu_data);
    signed char* output = static_cast<signed char*>(output_blob.gpu_data);
    const float* scale_in_ptr = scale_in_data_size > 1 ? static_cast<const float*>(scale_in_data.gpu_data) : 0;
    const float* scale_out_ptr = scale_out_data_size > 1 ? static_cast<const float*>(scale_out_data.gpu_data) : 0;
    const float* bias_ptr = bias_data_size > 1 ? static_cast<const float*>(bias_data.gpu_data) : 0;

    if ((scale_in_data_size > 1 && !scale_in_ptr)
            || (scale_out_data_size > 1 && !scale_out_ptr)
            || (bias_data_size > 1 && !bias_ptr))
        return -100;

    const bool vector_safe = ((reinterpret_cast<uintptr_t>(input) & 15u) == 0)
                             && ((reinterpret_cast<uintptr_t>(output) & 3u) == 0)
                             && (segment_count == 1 || (input_stride % 4 == 0 && output_stride % 4 == 0));

    switch (activation_type)
    {
    case 0:
        return requantize_cuda_launch<0>(input, output, scale_in_ptr, scale_out_ptr, bias_ptr,
                                         scale_in_data_size, scale_out_data_size, bias_data_size,
                                         scale_in_value, scale_out_value, bias_value,
                                         activation_param0, activation_param1,
                                         segment_count, segment_size, input_stride, output_stride, vector_safe, stream);
    case 1:
        return requantize_cuda_launch<1>(input, output, scale_in_ptr, scale_out_ptr, bias_ptr,
                                         scale_in_data_size, scale_out_data_size, bias_data_size,
                                         scale_in_value, scale_out_value, bias_value,
                                         activation_param0, activation_param1,
                                         segment_count, segment_size, input_stride, output_stride, vector_safe, stream);
    case 2:
        return requantize_cuda_launch<2>(input, output, scale_in_ptr, scale_out_ptr, bias_ptr,
                                         scale_in_data_size, scale_out_data_size, bias_data_size,
                                         scale_in_value, scale_out_value, bias_value,
                                         activation_param0, activation_param1,
                                         segment_count, segment_size, input_stride, output_stride, vector_safe, stream);
    case 3:
        return requantize_cuda_launch<3>(input, output, scale_in_ptr, scale_out_ptr, bias_ptr,
                                         scale_in_data_size, scale_out_data_size, bias_data_size,
                                         scale_in_value, scale_out_value, bias_value,
                                         activation_param0, activation_param1,
                                         segment_count, segment_size, input_stride, output_stride, vector_safe, stream);
    case 4:
        return requantize_cuda_launch<4>(input, output, scale_in_ptr, scale_out_ptr, bias_ptr,
                                         scale_in_data_size, scale_out_data_size, bias_data_size,
                                         scale_in_value, scale_out_value, bias_value,
                                         activation_param0, activation_param1,
                                         segment_count, segment_size, input_stride, output_stride, vector_safe, stream);
    case 5:
        return requantize_cuda_launch<5>(input, output, scale_in_ptr, scale_out_ptr, bias_ptr,
                                         scale_in_data_size, scale_out_data_size, bias_data_size,
                                         scale_in_value, scale_out_value, bias_value,
                                         activation_param0, activation_param1,
                                         segment_count, segment_size, input_stride, output_stride, vector_safe, stream);
    case 6:
        return requantize_cuda_launch<6>(input, output, scale_in_ptr, scale_out_ptr, bias_ptr,
                                         scale_in_data_size, scale_out_data_size, bias_data_size,
                                         scale_in_value, scale_out_value, bias_value,
                                         activation_param0, activation_param1,
                                         segment_count, segment_size, input_stride, output_stride, vector_safe, stream);
    default:
        return -100;
    }
}

} // namespace ncnn

#endif // NCNN_CUDA
