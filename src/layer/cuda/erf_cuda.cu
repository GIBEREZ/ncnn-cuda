// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "erf_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

static int erf_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Erf %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static bool erf_cuda_valid(const CudaMat& blob)
{
    return !blob.empty() && blob.gpu_data
           && blob.dims >= 1 && blob.dims <= 4
           && blob.elemsize == sizeof(float);
}

__global__ void erf_kernel(const float* input, float* output, int size)
{
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (index + 3 < size)
    {
        const float4 in = *reinterpret_cast<const float4*>(input + index);
        float4 out;
        out.x = erff(in.x);
        out.y = erff(in.y);
        out.z = erff(in.z);
        out.w = erff(in.w);
        *reinterpret_cast<float4*>(output + index) = out;
    }
    else
    {
        for (int i = 0; i < 4 && index + i < size; i++)
            output[index + i] = erff(input[index + i]);
    }
}

static int erf_cuda_launch(const float* input, float* output, int size, cudaStream_t stream)
{
    if (size == 0)
        return 0;

    const int threads_per_block = 256;
    const int vector_count = (size + 3) / 4;
    const int blocks_per_grid = (vector_count + threads_per_block - 1) / threads_per_block;

    erf_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, size);

    return erf_check_launch(input == output ? "inplace" : "forward");
}

// Borrowed views need scalar accesses and independent channel strides.
static __global__ void erf_view_kernel(const float* input, float* output, int count, int plane,
                                       size_t input_step, size_t output_step)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const int q = i / plane;
    const int j = i - q * plane;
    const float x = input[q * input_step + j];
    output[q * output_step + j] = erff(x);
}

template<bool bf16>
static __global__ void erf_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                      int input_padding, int output_padding)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const int q = input_padding || output_padding ? i / channel_size : 0;
    const unsigned short bits = input[i + q * input_padding];
    const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    const float y = erff(x);
    output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                          : __half_as_ushort(__float2half_rn(y));
}

int erf_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
{
    const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Erf %s failed  get_stream returned %d", path, ret);
        return ret;
    }

    if (input_blob.elemsize != sizeof(float))
    {
        const int channel_size = input_blob.w * input_blob.h * input_blob.d;
        const int count = channel_size * input_blob.c;
        const int input_padding = (int)input_blob.cstep - channel_size;
        const int output_padding = (int)output_blob.cstep - channel_size;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        const unsigned short* src = static_cast<const unsigned short*>(input_blob.gpu_data);
        unsigned short* dst = static_cast<unsigned short*>(output_blob.gpu_data);
        if (opt.use_bf16_storage)
            erf_16_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding);
        else
            erf_16_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding);
        return erf_check_launch(path);
    }

    if (!erf_cuda_valid(input_blob) || !output_blob.gpu_data || output_blob.elemsize != sizeof(float))
        return -100;

    if (!input_blob.refcount || !output_blob.refcount || input_blob.cstep != output_blob.cstep)
    {
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        const int count = plane * input_blob.c;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        erf_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data),
            count, plane, input_blob.cstep, output_blob.cstep);
        return erf_check_launch(path);
    }

    return erf_cuda_launch(static_cast<const float*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data), input_blob.total(), stream);
}

int erf_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt)
{
    if (input_blob.elemsize != sizeof(float) || !input_blob.refcount)
        return erf_cuda(input_blob, input_blob, cmd, opt);

    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Erf inplace failed  get_stream returned %d", ret);
        return ret;
    }

    if (!erf_cuda_valid(input_blob))
        return -100;

    float* data = static_cast<float*>(input_blob.gpu_data);
    return erf_cuda_launch(data, data, input_blob.total(), stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
