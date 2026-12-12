// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "celu_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    __global__ static void celu_inplace_kernel(float* data, int count, int channel_size, size_t cstep, float alpha)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        size_t offset = i;
        if (cstep != channel_size)
            offset += (i / channel_size) * (cstep - channel_size);

        const float x = data[offset];
        if (x < 0.f)
            data[offset] = (expf(x / alpha) - 1.f) * alpha;
    }

    int celu_cuda_inplace(CudaMat& input_blob, float alpha)
    {
        if (input_blob.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  CUDA CELU inplace failed  expected FP32 input");
            return -1;
        }

        const int channel_size = input_blob.w * input_blob.h * input_blob.d;
        const int count = channel_size * input_blob.c;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        celu_inplace_kernel<<<blocks_per_grid, threads_per_block>>>(static_cast<float*>(input_blob.gpu_data), count, channel_size, input_blob.cstep, alpha);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CELU inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
