// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dropout_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    static int dropout_check_launch(const char* path)
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Dropout %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    __global__ void dropout_kernel(const float* input, float* output, int size, float scale)
    {
        const int vector_index = blockIdx.x * blockDim.x + threadIdx.x;
        const int index = vector_index * 4;

        if (index + 3 < size)
        {
            const float4 value = *reinterpret_cast<const float4*>(input + index);
            float4 result;
            result.x = value.x * scale;
            result.y = value.y * scale;
            result.z = value.z * scale;
            result.w = value.w * scale;
            *reinterpret_cast<float4*>(output + index) = result;
        }
        else
        {
            for (int i = 0; i < 4 && index + i < size; i++)
            {
                const int tail_index = index + i;
                output[tail_index] = input[tail_index] * scale;
            }
        }
    }

    static int dropout_cuda_launch(const float* input, float* output, int size, float scale)
    {
        if (size <= 0)
            return 0;

        const int block_size = 256;
        const int vector_count = (size + 3) / 4;
        const int grid_size = (vector_count + block_size - 1) / block_size;

        dropout_kernel<<<grid_size, block_size>>>(input, output, size, scale);

        return dropout_check_launch(input == output ? "inplace" : "forward");
    }

    int dropout_cuda(const CudaMat& input_blob, CudaMat& output_blob, float scale)
    {
        return dropout_cuda_launch(static_cast<const float*>(input_blob.gpu_data),
                                   static_cast<float*>(output_blob.gpu_data),
                                   input_blob.total(), scale);
    }

    int dropout_cuda_inplace(CudaMat& input_blob, float scale)
    {
        float* gpu_data = static_cast<float*>(input_blob.gpu_data);
        return dropout_cuda_launch(gpu_data, gpu_data, input_blob.total(), scale);
    }

} // namespace ncnn

#endif // NCNN_CUDA
