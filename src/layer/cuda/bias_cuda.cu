// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "bias_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    __global__ void bias_inplace_kernel(float* data, const float* bias, int channel_size, int channels, int cstep)
    {
        // Each thread processes one element
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= channels * cstep)
            return;

        // Determine which channel this element belongs to
        int ch = idx / cstep;
        int offset_in_ch = idx - ch * cstep;

        // Only process valid elements (skip padding at end of each channel)
        if (offset_in_ch >= channel_size)
            return;

        data[idx] += bias[ch];
    }

    int Bias_cuda::bias_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        cudaStream_t stream = nullptr;
        const int stream_ret = cmd.get_stream(stream);
        if (stream_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  get_stream returned %d", stream_ret);
            return stream_ret;
        }

        const int C = input_blob.c;
        const int channel_size = input_blob.w * input_blob.h * input_blob.d;

        int cstep = (int)input_blob.cstep;
        int total = C * cstep;

        int threads_per_block = 1024;
        int blocks_per_grid = (total + threads_per_block - 1) / threads_per_block;

        bias_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<float*>(input_blob.gpu_data),
            static_cast<const float*>(bias_blob.gpu_data),
            channel_size, C, cstep);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
