// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "ctrescalehu_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace ncnn {

    // The caller must supply unsigned 12-bit samples in the low bits of 16-bit words.
    static __global__ void ctrescalehu_kernel(const uint16_t* raw, int count, float slope, float intercept, float* hu)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index < count)
            hu[index] = fmaf(static_cast<float>(raw[index] & 0x0fffu), slope, intercept);
    }

    int ctrescalehu_cuda(const CudaMat& input_blob, CudaMat& output_blob, float slope, float intercept, CudaCompute& cmd, const Option& /*opt*/)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  get_stream returned %d", ret);
            return ret;
        }

        const int count = input_blob.w * input_blob.h * input_blob.d;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        ctrescalehu_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const uint16_t*>(input_blob.gpu_data), count, slope, intercept,
            static_cast<float*>(output_blob.gpu_data));

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA CTRescaleHU forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -2;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
