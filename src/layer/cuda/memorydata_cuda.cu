// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata_cuda.h"

#if NCNN_CUDA
#include <cuda_runtime.h>

namespace ncnn {

static __global__ void memorydata_kernel(const uint4* src, uint4* dst, unsigned count)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = src[i];
}

int memorydata_cuda(const CudaMat& data_gpu, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA MemoryData forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    const size_t bytes = (size_t)data_gpu.total() * data_gpu.elemsize;
    if (bytes > 64 * 1024)
    {
        // Model weights outlive replay but are not graph bindings. Only use
        // the large copy path outside capture, where no memcpy node is needed.
        cudaStreamCaptureStatus status;
        cudaError_t err = cudaStreamIsCapturing(stream, &status);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MemoryData forward failed  capture query failed  %s", cudaGetErrorString(err));
            return -1;
        }
        if (status == cudaStreamCaptureStatusNone)
        {
            err = cudaMemcpyAsync(output_blob.gpu_data, data_gpu.gpu_data, bytes, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA MemoryData forward failed  device copy failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }
    }

    // Both tensors have the same 16-byte padded channel layout.
    const unsigned count = (unsigned)(bytes / sizeof(uint4));
    const unsigned threads_per_block = 128;
    const unsigned blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
    memorydata_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const uint4*>(data_gpu.gpu_data), static_cast<uint4*>(output_blob.gpu_data), count);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA MemoryData forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
