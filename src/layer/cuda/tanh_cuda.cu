// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "tanh_cuda.h"

namespace ncnn {

__global__ void tanh_cuda_kernel(float* data, int size)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < size)
        data[index] = tanhf(data[index]);
}

int tanh_cuda_inplace(CudaMat& bottom_top_blob)
{
    const int size = bottom_top_blob.total();
    if (size == 0)
        return 0;

    const int block_size = 256;
    const int grid_size = (size + block_size - 1) / block_size;

    tanh_cuda_kernel<<<grid_size, block_size>>>(static_cast<float*>(bottom_top_blob.gpu_data), size);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace ncnn
