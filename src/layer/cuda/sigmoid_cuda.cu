// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// Sigmoid CUDA kernel: f(x) = 1 / (1 + exp(-x))

#include "sigmoid_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    __global__ void sigmoid_kernel(const float* input, float* output, int number)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;
        if (idxElement + 3 < number)
        {
            float4 vec_in = *(const float4*)&input[idxElement];
            float4 vec_out;
            vec_out.x = 1.0f / (1.0f + expf(-vec_in.x));
            vec_out.y = 1.0f / (1.0f + expf(-vec_in.y));
            vec_out.z = 1.0f / (1.0f + expf(-vec_in.z));
            vec_out.w = 1.0f / (1.0f + expf(-vec_in.w));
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
                    output[elem_idx] = 1.0f / (1.0f + expf(-val));
                }
            }
        }
    }

    int sigmoid_cuda(const CudaMat& input_blob, CudaMat& output_blob)
    {
        int number = input_blob.total();

        int total_threads_needed = (number + 3) / 4;
        int threads_per_block = 256;
        int blocks_per_grid = (total_threads_needed + threads_per_block - 1) / threads_per_block;

        sigmoid_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            number);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Sigmoid forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int sigmoid_cuda_inplace(CudaMat& input_blob)
    {
        int number = input_blob.total();
        int total_threads_needed = (number + 3) / 4;
        int threads_per_block = 256;
        int blocks_per_grid = (total_threads_needed + threads_per_block - 1) / threads_per_block;

        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        sigmoid_kernel<<<blocks_per_grid, threads_per_block>>>(gpu_data, gpu_data, number);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Sigmoid inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
