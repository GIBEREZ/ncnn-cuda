// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "relu_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    /**
     * CUDA ReLU kernel and its C++ API interface.
     * @param input_blob input tensor - linear array pointer
     * @param output_blob output tensor - linear array pointer
     * @param number number of elements in the linear array
     * In CUDA kernel, x (const float* x) is just a pointer to a contiguous memory
     * linear array; it neither knows nor cares about dimensions (shape).
     */
    __global__ void relu_kernel(const float* input_blob, float* output_blob, int number, float slope)
    {
        // calculate global thread index
        unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
        unsigned int idxElement = idx * 4;
        if (idxElement + 3 < number)
        {
            float4 vec_in = *(float4*)&input_blob[idxElement];
            float4 vec_out;

            vec_out.x = vec_in.x > 0.0f ? vec_in.x : vec_in.x * slope;
            vec_out.y = vec_in.y > 0.0f ? vec_in.y : vec_in.y * slope;
            vec_out.z = vec_in.z > 0.0f ? vec_in.z : vec_in.z * slope;
            vec_out.w = vec_in.w > 0.0f ? vec_in.w : vec_in.w * slope;

            *(float4*)&output_blob[idxElement] = vec_out;
        }
        else
        {
            for (int i = 0; i < 4; i++)
            {
                unsigned int elem_idx = idxElement + i;
                if (elem_idx < number)
                {
                    float val = input_blob[elem_idx];
                    output_blob[elem_idx] = val > 0.0f ? val : val * slope;
                }
            }
        }
    }

    int relu_cuda(const CudaMat& input_blob, CudaMat& output_blob, int number, float slope)
    {
        int threads_per_block = 1024;                                                             // threads per block
        int vec_size = 16 / input_blob.elemsize;                                                  // elements per thread (guarantee 16B alignment)
        int total_threads_needed = (number + vec_size - 1) / vec_size;                            // total threads needed for the entire array
        int blocks_per_grid = (total_threads_needed + threads_per_block - 1) / threads_per_block; // number of thread blocks in grid (ceil division)

        relu_kernel<<<blocks_per_grid, threads_per_block>>>(static_cast<const float*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data), number, slope);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ReLU %s failed  kernel launch failed  %s", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
