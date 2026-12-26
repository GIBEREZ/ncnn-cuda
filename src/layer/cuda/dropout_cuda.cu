// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dropout_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

    static int dropout_check_launch(const char* path)
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Dropout %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    __global__ void dropout_kernel(const float* input, float* output, int size, float scale)
    {
        const int vector_index = blockIdx.x * blockDim.x + threadIdx.x;
        const int index = vector_index * 4;

        if (index + 3 < size)
        {
            const float4 value = *reinterpret_cast<const float4*>(input + index);
            float4 result;
            result.x = value.x * scale;
            result.y = value.y * scale;
            result.z = value.z * scale;
            result.w = value.w * scale;
            *reinterpret_cast<float4*>(output + index) = result;
        }
        else
        {
            for (int i = 0; i < 4 && index + i < size; i++)
            {
                const int tail_index = index + i;
                output[tail_index] = input[tail_index] * scale;
            }
        }
    }

    static int dropout_cuda_launch(const float* input, float* output, int size, float scale, cudaStream_t stream)
    {
        if (size <= 0)
            return 0;

        const int threads_per_block = 256;
        const int vector_count = (size + 3) / 4;
        const int blocks_per_grid = (vector_count + threads_per_block - 1) / threads_per_block;

        dropout_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, size, scale);

        return dropout_check_launch(input == output ? "inplace" : "forward");
    }

    template<bool bf16>
    static __global__ void dropout_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                          int input_padding, int output_padding, float scale)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = input_padding || output_padding ? i / channel_size : 0;
        const unsigned short bits = input[i + q * input_padding];
        const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        const float y = x * scale;
        output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                              : __half_as_ushort(__float2half_rn(y));
    }

    int dropout_cuda(const CudaMat& input_blob, CudaMat& output_blob, float scale, CudaCompute& cmd, const Option& opt)
    {
        const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Dropout %s failed  get_stream returned %d", path, ret);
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
                dropout_16_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding, scale);
            else
                dropout_16_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding, scale);
            return dropout_check_launch(path);
        }

        return dropout_cuda_launch(static_cast<const float*>(input_blob.gpu_data),
                                   static_cast<float*>(output_blob.gpu_data),
                                   input_blob.total(), scale, stream);
    }

    int dropout_cuda_inplace(CudaMat& input_blob, float scale, CudaCompute& cmd, const Option& opt)
    {
        if (input_blob.elemsize != sizeof(float))
            return dropout_cuda(input_blob, input_blob, scale, cmd, opt);

        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Dropout inplace failed  get_stream returned %d", ret);
            return ret;
        }

        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        return dropout_cuda_launch(gpu_data, gpu_data, input_blob.total(), scale, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
