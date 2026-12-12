// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "relu_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

    /**
     * CUDA ReLU kernel and its C++ API interface.
     * @param input_blob input tensor - linear array pointer
     * @param output_blob output tensor - linear array pointer
     * @param number number of elements in the linear array
     * In CUDA kernel, x (const float* x) is just a pointer to a contiguous memory
     * linear array; it neither knows nor cares about dimensions (shape).
     */
    __global__ void relu_kernel(const float* input_blob, float* output_blob, int number, float slope)
    {
        // calculate global thread index
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;
        if (idxElement + 3 < number)
        {
            float4 vec_in = *(float4*)&input_blob[idxElement];
            float4 vec_out;

            vec_out.x = vec_in.x > 0.0f ? vec_in.x : vec_in.x * slope;
            vec_out.y = vec_in.y > 0.0f ? vec_in.y : vec_in.y * slope;
            vec_out.z = vec_in.z > 0.0f ? vec_in.z : vec_in.z * slope;
            vec_out.w = vec_in.w > 0.0f ? vec_in.w : vec_in.w * slope;

            *(float4*)&output_blob[idxElement] = vec_out;
        }
        else
        {
            for (int i = 0; i < 4; i++)
            {
                unsigned int elem_idx = idxElement + i;
                if (elem_idx < number)
                {
                    float val = input_blob[elem_idx];
                    output_blob[elem_idx] = val > 0.0f ? val : val * slope;
                }
            }
        }
    }

    template<bool bf16>
    static __global__ void relu_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                          int input_padding, int output_padding, float slope)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = input_padding || output_padding ? i / channel_size : 0;
        const unsigned short bits = input[i + q * input_padding];
        const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        const float y = x < 0.f ? (slope == 0.f ? 0.f : x * slope) : x;
        output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                              : __half_as_ushort(__float2half_rn(y));
    }

    int relu_cuda(const CudaMat& input_blob, CudaMat& output_blob, int number, float slope, const Option& opt)
    {
        if (input_blob.elemsize != sizeof(float))
        {
            const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
            if (input_blob.elemsize != 2u || output_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
            {
                NCNN_LOGE("  *  CUDA ReLU %s failed  expected FP16 or BF16 tensors with matching storage options", path);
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
                relu_16_kernel<true><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding, slope);
            else
                relu_16_kernel<false><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding, slope);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA ReLU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        int threads_per_block = 1024;                                                             // threads per block
        int vec_size = 16 / input_blob.elemsize;                                                  // elements per thread (guarantee 16B alignment)
        int total_threads_needed = (number + vec_size - 1) / vec_size;                            // total threads needed for the entire array
        int blocks_per_grid = (total_threads_needed + threads_per_block - 1) / threads_per_block; // number of thread blocks in grid (ceil division)

        relu_kernel<<<blocks_per_grid, threads_per_block>>>(static_cast<const float*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data), number, slope);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ReLU %s failed  kernel launch failed  %s", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
