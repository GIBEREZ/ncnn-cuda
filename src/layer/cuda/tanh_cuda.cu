// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "tanh_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    __global__ void tanh_kernel(float* data, int size)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < size)
            data[index] = tanhf(data[index]);
    }

    int tanh_cuda_inplace(CudaMat& input_blob)
    {
        const int size = input_blob.total();
        if (size == 0)
            return 0;

        const int block_size = 256;
        const int grid_size = (size + block_size - 1) / block_size;

        tanh_kernel<<<grid_size, block_size>>>(static_cast<float*>(input_blob.gpu_data), size);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA TanH inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
