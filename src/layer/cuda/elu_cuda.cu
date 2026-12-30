// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "elu_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    static __device__ __forceinline__ float elu_value(float x, float alpha)
    {
        return x < 0.f ? alpha * (expf(x) - 1.f) : x;
    }

    __global__ void elu_kernel(const float* input, float* output, int number, float alpha)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;

        if (idxElement + 3 < number)
        {
            float4 vec_in = *(const float4*)&input[idxElement];
            float4 vec_out;
            vec_out.x = elu_value(vec_in.x, alpha);
            vec_out.y = elu_value(vec_in.y, alpha);
            vec_out.z = elu_value(vec_in.z, alpha);
            vec_out.w = elu_value(vec_in.w, alpha);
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
                    output[elem_idx] = elu_value(val, alpha);
                }
            }
        }
    }

    // Borrowed views need scalar accesses and independent channel strides.
    static __global__ void elu_view_kernel(const float* input, float* output, int count, int plane,
                                           size_t input_step, size_t output_step, float alpha)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        const int j = i - q * plane;
        const float x = input[q * input_step + j];
        output[q * output_step + j] = elu_value(x, alpha);
    }

    template<bool bf16>
    static __global__ void elu_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                          int input_padding, int output_padding, float alpha)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = input_padding || output_padding ? i / channel_size : 0;
        const unsigned short bits = input[i + q * input_padding];
        const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        const float y = elu_value(x, alpha);
        output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                              : __half_as_ushort(__float2half_rn(y));
    }

    int elu_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, CudaCompute& cmd, const Option& opt)
    {
        [[maybe_unused]] const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ELU %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.elemsize != sizeof(float))
        {
            if (input_blob.elemsize != 2u || output_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
            {
                NCNN_LOGE("  *  CUDA ELU %s failed  expected FP16 or BF16 tensors with matching storage options", path);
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
                elu_16_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding, alpha);
            else
                elu_16_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, count, channel_size, input_padding, output_padding, alpha);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA ELU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        if (!input_blob.refcount || !output_blob.refcount || input_blob.cstep != output_blob.cstep)
        {
            const int plane = input_blob.w * input_blob.h * input_blob.d;
            const int count = plane * input_blob.c;
            const int threads_per_block = 256;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            elu_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data),
                count, plane, input_blob.cstep, output_blob.cstep, alpha);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA ELU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        int number = input_blob.total();

        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        elu_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            number, alpha);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ELU forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int elu_cuda_inplace(CudaMat& input_blob, float alpha, CudaCompute& cmd, const Option& opt)
    {
        if (input_blob.elemsize != sizeof(float) || !input_blob.refcount)
            return elu_cuda(input_blob, input_blob, alpha, cmd, opt);

        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ELU inplace failed  get_stream returned %d", ret);
            return ret;
        }

        int number = input_blob.total();
        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        elu_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            gpu_data, gpu_data, number, alpha);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ELU inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
