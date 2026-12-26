// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// Exp CUDA kernel: output = base ^ (scale * x + shift)
//   base = -1 → exp(scale * x + shift)
//   base > 0  → pow(base, scale * x + shift)

#include "exp_cuda.h"

#if NCNN_CUDA

#include <float.h>

namespace ncnn {

    __global__ void exp_kernel(const float* input, float* output, int number,
                               float base, float scale, float shift)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;

        if (base <= 0.f) // pure exp: exp(scale * x + shift)
        {
            if (idxElement + 3 < number)
            {
                float4 vec_in = *(const float4*)&input[idxElement];
                float4 vec_out;
                vec_out.x = expf(scale * vec_in.x + shift);
                vec_out.y = expf(scale * vec_in.y + shift);
                vec_out.z = expf(scale * vec_in.z + shift);
                vec_out.w = expf(scale * vec_in.w + shift);
                *(float4*)&output[idxElement] = vec_out;
            }
            else
            {
                for (int i = 0; i < 4; i++)
                {
                    unsigned int elem_idx = idxElement + i;
                    if (elem_idx < number)
                        output[elem_idx] = expf(scale * input[elem_idx] + shift);
                }
            }
        }
        else // pow: base ^ (scale * x + shift) = exp((scale*x+shift) * log(base))
        {
            float log_base = logf(base);
            if (idxElement + 3 < number)
            {
                float4 vec_in = *(const float4*)&input[idxElement];
                float4 vec_out;
                vec_out.x = expf((scale * vec_in.x + shift) * log_base);
                vec_out.y = expf((scale * vec_in.y + shift) * log_base);
                vec_out.z = expf((scale * vec_in.z + shift) * log_base);
                vec_out.w = expf((scale * vec_in.w + shift) * log_base);
                *(float4*)&output[idxElement] = vec_out;
            }
            else
            {
                for (int i = 0; i < 4; i++)
                {
                    unsigned int elem_idx = idxElement + i;
                    if (elem_idx < number)
                        output[elem_idx] = expf((scale * input[elem_idx] + shift) * log_base);
                }
            }
        }
    }

    int exp_cuda(const CudaMat& input_blob, CudaMat& output_blob, float base, float scale, float shift, CudaCompute& cmd, const Option& opt)
    {
        (void)opt;
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Exp forward failed  get_stream returned %d", ret);
            return ret;
        }

        int number = input_blob.total();

        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        exp_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            number, base, scale, shift);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Exp forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int exp_cuda_inplace(CudaMat& input_blob, float base, float scale, float shift, CudaCompute& cmd, const Option& opt)
    {
        (void)opt;
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Exp inplace failed  get_stream returned %d", ret);
            return ret;
        }

        int number = input_blob.total();
        int threads_per_block = 256;
        int total_threads = (number + 3) / 4;
        int blocks_per_grid = (total_threads + threads_per_block - 1) / threads_per_block;

        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        exp_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            gpu_data, gpu_data, number, base, scale, shift);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Exp inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
