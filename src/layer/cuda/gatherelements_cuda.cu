// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gatherelements_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

    template<typename T>
    __global__ void gatherelements_kernel(const T* data, const int32_t* indices, T* output,
                                          int count, int plane, int w, int h, int indices_cstep, int output_cstep,
                                          int sx, int sy, int sz, int sc, int axis_stride, int extent)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        const int pos = i - q * plane;
        const int dst = q * output_cstep + pos;
        int index = indices[q * indices_cstep + pos];
        if (index < 0)
            index += extent;

        // Indices outside [-extent, extent) produce zero without a device-to-host check.
        if ((unsigned int)index >= (unsigned int)extent)
        {
            output[dst] = 0;
            return;
        }

        const int row = pos / w;
        const int x = pos - row * w;
        const int z = row / h;
        const int y = row - z * h;
        const int src = q * sc + z * sz + y * sy + x * sx + index * axis_stride;
        output[dst] = data[src];
    }

    template<typename T>
    static int launch_gatherelements(const CudaMat& data, const CudaMat& indices, CudaMat& output_blob, int slot, cudaStream_t stream)
    {
        const int shape[] = {data.w, data.h, data.d, data.c};
        int strides[] = {1, data.w, data.w * data.h, (int)data.cstep};
        // Replace only the gather coordinate. All other coordinates keep the data strides.
        const int axis_stride = strides[slot];
        strides[slot] = 0;

        const int plane = indices.w * indices.h * indices.d;
        const int count = plane * indices.c;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        gatherelements_kernel<T><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(data.gpu_data), static_cast<const int32_t*>(indices.gpu_data),
            static_cast<T*>(output_blob.gpu_data), count, plane, indices.w, indices.h,
            (int)indices.cstep, (int)output_blob.cstep, strides[0], strides[1], strides[2], strides[3],
            axis_stride, shape[slot]);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA GatherElements forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int gatherelements_cuda(const CudaMat& data, const CudaMat& indices, CudaMat& output_blob, int slot, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GatherElements forward failed  get_stream returned %d", ret);
            return ret;
        }

        // Copy raw words so NaN payloads, signed zero and quantized bytes are preserved.
        if (data.elemsize == 4u)
            return launch_gatherelements<uint32_t>(data, indices, output_blob, slot, stream);
        if (data.elemsize == 2u)
            return launch_gatherelements<uint16_t>(data, indices, output_blob, slot, stream);
        return launch_gatherelements<uint8_t>(data, indices, output_blob, slot, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
