// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// SELU CUDA kernel: f(x) = lambda * (x if x > 0 else alpha * (exp(x) - 1))

#include "selu_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    __global__ void selu_kernel(const float* input, float* output, int number,
                                float alpha, float lambda)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;

        if (idxElement + 3 < number)
        {
            float4 vec_in = *(const float4*)&input[idxElement];
            float4 vec_out;
            vec_out.x = vec_in.x > 0.f ? lambda * vec_in.x : lambda * alpha * (expf(vec_in.x) - 1.f);
            vec_out.y = vec_in.y > 0.f ? lambda * vec_in.y : lambda * alpha * (expf(vec_in.y) - 1.f);
            vec_out.z = vec_in.z > 0.f ? lambda * vec_in.z : lambda * alpha * (expf(vec_in.z) - 1.f);
            vec_out.w = vec_in.w > 0.f ? lambda * vec_in.w : lambda * alpha * (expf(vec_in.w) - 1.f);
            *(float4*)&output[idxElement] = vec_out;
        }
        else
        {
            for (int i = 0; i < 4; i++)
            {
                unsigned int elem_idx = idxElement + i;
                if (elem_idx < number)
                {
                    float val = input[elem_idx];
                    output[elem_idx] = val > 0.f ? lambda * val : lambda * alpha * (expf(val) - 1.f);
                }
            }
        }
    }

    template<bool bf16>
    static __global__ void selu_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                          int input_padding, int output_padding, float alpha, float lambda)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = input_padding || output_padding ? i / channel_size : 0;
        const unsigned short bits = input[i + q * input_padding];
        const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        const float y = x < 0.f ? (expf(x) - 1.f) * (alpha * lambda) : x * lambda;
        output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                              : __half_as_ushort(__float2half_rn(y));
    }

    int selu_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float lambda, CudaCompute& cmd, const Option& opt)
    {
        [[maybe_unused]] const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA SELU %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.elemsize != sizeof(float))
        {
            if (input_blob.elemsize != 2u || output_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
            {
                NCNN_LOGE("  *  CUDA SELU %s failed  expected FP16 or BF16 tensors with matching storage options", path);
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
                selu_16_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding, alpha, lambda);
            else
                selu_16_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding, alpha, lambda);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA SELU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        int number = input_blob.total();

        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        selu_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            number, alpha, lambda);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA SELU forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int selu_cuda_inplace(CudaMat& input_blob, float alpha, float lambda, CudaCompute& cmd, const Option& opt)
    {
        if (input_blob.elemsize != sizeof(float))
            return selu_cuda(input_blob, input_blob, alpha, lambda, cmd, opt);

        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA SELU inplace failed  get_stream returned %d", ret);
            return ret;
        }

        int number = input_blob.total();
        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        selu_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            gpu_data, gpu_data, number, alpha, lambda);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA SELU inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
