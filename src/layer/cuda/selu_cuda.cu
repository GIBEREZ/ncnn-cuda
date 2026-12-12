// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// SELU CUDA kernel: f(x) = lambda * (x if x > 0 else alpha * (exp(x) - 1))

#include "selu_cuda.h"

#if NCNN_CUDA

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

    int selu_cuda(const CudaMat& input_blob, CudaMat& output_blob, float alpha, float lambda)
    {
        int number = input_blob.total();

        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        selu_kernel<<<blocks_per_grid, threads_per_block>>>(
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

    int selu_cuda_inplace(CudaMat& input_blob, float alpha, float lambda)
    {
        int number = input_blob.total();
        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        selu_kernel<<<blocks_per_grid, threads_per_block>>>(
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
