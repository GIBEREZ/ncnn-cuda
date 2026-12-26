// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "bnll_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    __device__ __forceinline__ float bnll_activation(float x)
    {
        if (x > 0.0f)
        {
            if (x > 20.0f)
                return x;
            return x + log1pf(expf(-x));
        }
        if (x < -20.0f)
            return 0.0f;
        return log1pf(expf(x));
    }

    __device__ __forceinline__ float bnll_activation_fast(float x)
    {
        const float threshold = 20.0f;
        if (x > threshold)
            return x;
        if (x < -threshold)
            return 0.0f;

        return x > 0.0f ? x + log1pf(__expf(-x)) : log1pf(__expf(x));
    }

    __global__ void bnll_inplace_kernel(float* input, const int Number)
    {
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;
        if (idxElement >= Number)
            return;

        if (idxElement + 3 < Number)
        {
            const float4 vec_in = *reinterpret_cast<const float4*>(input + idxElement);

            float4 vec_out;
            vec_out.x = bnll_activation(vec_in.x);
            vec_out.y = bnll_activation(vec_in.y);
            vec_out.z = bnll_activation(vec_in.z);
            vec_out.w = bnll_activation(vec_in.w);

            *reinterpret_cast<float4*>(input + idxElement) = vec_out;
        }
        else
        {
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                int pos = idxElement + i;
                if (pos < Number)
                {
                    input[pos] = bnll_activation(input[pos]);
                }
            }
        }
    }

    int bnll_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt)
    {
        (void)opt;
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BNLL inplace failed  get_stream returned %d", ret);
            return ret;
        }

        int size = input_blob.total();

        int threads_per_block = 256;
        int vec_size = 16 / input_blob.elemsize;
        int total_threads_needed = (size + vec_size - 1) / vec_size;
        int blocks_per_grid = (total_threads_needed + threads_per_block - 1) / threads_per_block;

        bnll_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<float*>(input_blob.gpu_data), size);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA BNLL inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
