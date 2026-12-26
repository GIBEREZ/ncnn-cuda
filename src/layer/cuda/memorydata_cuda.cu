// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "memorydata_cuda.h"

#if NCNN_CUDA
#include <cuda_runtime.h>

namespace ncnn {

// Small constants fit in a few thread blocks. Keep these copies on the compute stream.
static __global__ void memorydata_copy_small_kernel(const uint4* src, uint4* dst, unsigned count)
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
    cudaError_t err;
    if (bytes <= 64 * 1024 && bytes % sizeof(uint4) == 0)
    {
        const unsigned count = (unsigned)(bytes / sizeof(uint4));
        memorydata_copy_small_kernel<<<(count + 127) / 128, 128, 0, stream>>>((const uint4*)data_gpu.gpu_data, (uint4*)output_blob.gpu_data, count);
        err = cudaGetLastError();
    }
    else
    {
        err = cudaMemcpyAsync(output_blob.gpu_data, data_gpu.gpu_data, bytes, cudaMemcpyDeviceToDevice, stream);
    }
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA MemoryData forward failed  device copy failed  %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
