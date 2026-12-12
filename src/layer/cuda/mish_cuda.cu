// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// Mish CUDA kernel: y = x * tanh(softplus(x)), softplus(x) = ln(1 + exp(x))

#include "mish_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    __global__ void mish_kernel(const float* input, float* output, int number)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;
        if (idxElement + 3 < number)
        {
            float4 vec_in = *(const float4*)&input[idxElement];
            float4 vec_out;
            vec_out.x = vec_in.x * tanhf(logf(expf(vec_in.x) + 1.f));
            vec_out.y = vec_in.y * tanhf(logf(expf(vec_in.y) + 1.f));
            vec_out.z = vec_in.z * tanhf(logf(expf(vec_in.z) + 1.f));
            vec_out.w = vec_in.w * tanhf(logf(expf(vec_in.w) + 1.f));
            *(float4*)&output[idxElement] = vec_out;
        }
        else
        {
            for (int i = 0; i < 4; i++)
            {
                unsigned int elem_idx = idxElement + i;
                if (elem_idx < number)
                {
                    float x = input[elem_idx];
                    output[elem_idx] = x * tanhf(logf(expf(x) + 1.f));
                }
            }
        }
    }

    int mish_cuda(const CudaMat& input_blob, CudaMat& output_blob)
    {
        int number = input_blob.total();

        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        mish_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            number);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Mish forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int mish_cuda_inplace(CudaMat& input_blob)
    {
        int number = input_blob.total();
        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        mish_kernel<<<blocks_per_grid, threads_per_block>>>(gpu_data, gpu_data, number);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Mish inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
