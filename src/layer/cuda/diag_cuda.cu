// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "diag_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    template<typename T>
    static __global__ void diag_kernel(const T* src, T* dst, int width, int count, int diagonal, bool extract)
    {
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        if (extract)
        {
            const int offset = diagonal >= 0 ? diagonal : -diagonal * width;
            dst[i] = src[offset + i * (width + 1)];
        }
        else
        {
            const int row = i / width;
            const int col = i % width;
            dst[i] = col - row == diagonal ? src[diagonal >= 0 ? row : col] : T(0);
        }
    }

    // A 16-byte packet intersects at most one diagonal entry when the row
    // stride is at least one packet. Store the other lanes as exact zero bits.
    template<typename T>
    static __global__ void diag_vector_kernel(const T* src, uint4* dst, unsigned int packets, unsigned int offset,
                                              unsigned int stride, unsigned int length)
    {
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= packets)
            return;
        constexpr unsigned int lanes = 16 / sizeof(T);
        const unsigned int first = i * lanes;
        const unsigned int k = first > offset ? (first - offset + stride - 1) / stride : 0;
        const unsigned int lane = offset + k * stride - first;
        uint4 out = make_uint4(0u, 0u, 0u, 0u);
        if (k < length && lane < lanes)
        {
            const unsigned int byte = lane * sizeof(T);
            const unsigned int bits = (unsigned int)src[k] << ((byte & 3) * 8);
            out = make_uint4(byte < 4 ? bits : 0u, byte / 4 == 1 ? bits : 0u, byte / 4 == 2 ? bits : 0u, byte >= 12 ? bits : 0u);
        }
        dst[i] = out;
    }

    template<typename T>
    static void diag_launch(const CudaMat& input_blob, CudaMat& output_blob, int diagonal, cudaStream_t stream)
    {
        const bool extract = input_blob.dims == 2;
        const int width = extract ? input_blob.w : output_blob.w;
        const unsigned int count = output_blob.w * output_blob.h;
        const unsigned int threads_per_block = 128;
        if (!extract && width >= 64 && output_blob.refcount)
        {
            const unsigned int packets = (count + 16 / sizeof(T) - 1) / (16 / sizeof(T));
            const unsigned int blocks_per_grid = (packets + threads_per_block - 1) / threads_per_block;
            const unsigned int offset = diagonal >= 0 ? diagonal : -diagonal * width;
            diag_vector_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                (const T*)input_blob.gpu_data, (uint4*)output_blob.gpu_data, packets, offset, width + 1, input_blob.w);
        }
        else
        {
            const unsigned int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
            diag_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                (const T*)input_blob.gpu_data, (T*)output_blob.gpu_data, width, count, diagonal, extract);
        }
    }

    int diag_cuda(const CudaMat& input_blob, CudaMat& output_blob, int diagonal, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Diag forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 4u)
            diag_launch<unsigned int>(input_blob, output_blob, diagonal, stream);
        else if (input_blob.elemsize == 2u)
            diag_launch<unsigned short>(input_blob, output_blob, diagonal, stream);
        else
            diag_launch<unsigned char>(input_blob, output_blob, diagonal, stream);

        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Diag forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
