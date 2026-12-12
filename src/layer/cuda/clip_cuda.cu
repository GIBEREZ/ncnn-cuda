// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "clip_cuda.h"

#if NCNN_CUDA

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

    int clip_cuda(const CudaMat& input_blob, CudaMat& output_blob, float min, float max)
    {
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

    int clip_cuda_inplace(CudaMat& input_blob, float min, float max)
    {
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
