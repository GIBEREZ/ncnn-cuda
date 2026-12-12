// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "clip_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    __global__ void clip_kernel(const float* input, float* output, int number, float min, float max)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;
        if (idxElement + 3 < number)
        {
            float4 vec_in = *(const float4*)&input[idxElement];
            float4 vec_out;
            vec_out.x = fminf(fmaxf(vec_in.x, min), max);
            vec_out.y = fminf(fmaxf(vec_in.y, min), max);
            vec_out.z = fminf(fmaxf(vec_in.z, min), max);
            vec_out.w = fminf(fmaxf(vec_in.w, min), max);
            *(float4*)&output[idxElement] = vec_out;
        }
        else
        {
            for (int i = 0; i < 4; i++)
            {
                int pos = idxElement + i;
                if (pos < number)
                {
                    float val = input[pos];
                    output[pos] = fminf(fmaxf(val, min), max);
                }
            }
        }
    }

    __global__ void clip_inplace_kernel(float* data, int number, float min, float max)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;
        if (idxElement + 3 < number)
        {
            float4 vec_in = *(float4*)data;
            // Manual indexed access
            float4 vec_out;
            float* ptr = data + idxElement;
            vec_out.x = fminf(fmaxf(ptr[0], min), max);
            vec_out.y = fminf(fmaxf(ptr[1], min), max);
            vec_out.z = fminf(fmaxf(ptr[2], min), max);
            vec_out.w = fminf(fmaxf(ptr[3], min), max);
            *(float4*)(data + idxElement) = vec_out;
        }
        else
        {
            for (int i = 0; i < 4; i++)
            {
                int pos = idxElement + i;
                if (pos < number)
                {
                    data[pos] = fminf(fmaxf(data[pos], min), max);
                }
            }
        }
    }

    template<bool bf16>
    static __global__ void clip_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                          int input_padding, int output_padding, float min, float max)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = input_padding || output_padding ? i / channel_size : 0;
        const unsigned short bits = input[i + q * input_padding];
        const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        const float clipped = x < min ? min : x;
        const float y = clipped > max ? max : clipped;
        output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                              : __half_as_ushort(__float2half_rn(y));
    }

    int clip_cuda(const CudaMat& input_blob, CudaMat& output_blob, float min, float max, const Option& opt)
    {
        if (input_blob.elemsize != sizeof(float))
        {
            const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
            if (input_blob.elemsize != 2u || output_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
            {
                NCNN_LOGE("  *  CUDA Clip %s failed  expected FP16 or BF16 tensors with matching storage options", path);
                return -1;
            }
            const int channel_size = input_blob.w * input_blob.h * input_blob.d;
            const int count = channel_size * input_blob.c;
            const int input_padding = (int)input_blob.cstep - channel_size;
            const int output_padding = (int)output_blob.cstep - channel_size;
            const int threads_per_block = 256;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            const unsigned short* src = static_cast<const unsigned short*>(input_blob.gpu_data);
            unsigned short* dst = static_cast<unsigned short*>(output_blob.gpu_data);
            if (opt.use_bf16_storage)
                clip_16_kernel<true><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding, min, max);
            else
                clip_16_kernel<false><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding, min, max);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Clip %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        int number = input_blob.total();

        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;
        clip_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            number, min, max);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Clip forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int clip_cuda_inplace(CudaMat& input_blob, float min, float max, const Option& opt)
    {
        if (input_blob.elemsize != sizeof(float))
            return clip_cuda(input_blob, input_blob, min, max, opt);

        int number = input_blob.total();
        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;
        clip_inplace_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<float*>(input_blob.gpu_data), number, min, max);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Clip inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
