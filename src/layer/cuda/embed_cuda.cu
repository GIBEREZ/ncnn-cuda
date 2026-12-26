// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "embed_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    template<typename T>
    __global__ void embed_kernel(const int* indices, float* output, const T* weights, const float* bias,
                                 int input_dim, int num_output, int count, float weight_scale)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int row = i / num_output;
        const int col = i - row * num_output;
        const int word = min(max(indices[row], 0), input_dim - 1);
        float value = weights[word * num_output + col];
#if NCNN_INT8
        if (sizeof(T) == 1)
            value = __fmul_rn(value, __fdiv_rn(1.f, weight_scale));
#endif
        output[i] = bias ? value + bias[col] : value;
    }

    int embed_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weights,
                   const CudaMat& bias, int input_dim, float weight_scale, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Embed forward failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        const int count = output_blob.w * output_blob.h;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        const int* indices = static_cast<const int*>(input_blob.gpu_data);
        float* output = static_cast<float*>(output_blob.gpu_data);
        const float* offsets = static_cast<const float*>(bias.gpu_data);
#if NCNN_INT8
        if (weights.elemsize == 1u)
            embed_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(indices, output, static_cast<const signed char*>(weights.gpu_data),
                                                                  offsets, input_dim, output_blob.w, count, weight_scale);
        else
#endif
            embed_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(indices, output, static_cast<const float*>(weights.gpu_data),
                                                                  offsets, input_dim, output_blob.w, count, weight_scale);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Embed forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
