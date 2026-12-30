// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "expanddims_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    // A rank change can add or remove a padded channel boundary. Map long
    // planes directly to rows of blocks and avoid division in every lane.
    template<typename T>
    static __global__ void expanddims_plane_kernel(const T* src, T* dst, unsigned int width, size_t input_pitch, size_t output_pitch)
    {
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < width)
            dst[blockIdx.y * output_pitch + i] = src[blockIdx.y * input_pitch + i];
    }

    template<typename T>
    static __global__ void expanddims_kernel(const T* src, T* dst, unsigned int count, unsigned int in_plane, size_t in_step, unsigned int out_plane, size_t out_step)
    {
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < count)
        {
            const size_t from = i + i / in_plane * (in_step - in_plane);
            const size_t to = i + i / out_plane * (out_step - out_plane);
            dst[to] = src[from];
        }
    }

    template<typename T>
    static void expanddims_launch(const CudaMat& input_blob, CudaMat& output_blob, cudaStream_t stream)
    {
        const T* src = (const T*)input_blob.gpu_data;
        T* dst = (T*)output_blob.gpu_data;
        const unsigned int in_plane = input_blob.w * input_blob.h * input_blob.d;
        const unsigned int out_plane = output_blob.w * output_blob.h * output_blob.d;
        const bool in_dense = input_blob.c == 1 || input_blob.cstep == in_plane;
        const bool out_dense = output_blob.c == 1 || output_blob.cstep == out_plane;
        const unsigned int width = in_dense ? out_plane : in_plane;
        const unsigned int rows = in_dense ? output_blob.c : input_blob.c;
        const unsigned int threads_per_block = 128;
        if ((in_dense || out_dense) && width >= 64 && rows <= 65535)
        {
            const dim3 blocks_per_grid((width + threads_per_block - 1) / threads_per_block, rows);
            expanddims_plane_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                src, dst, width, in_dense ? width : input_blob.cstep, out_dense ? width : output_blob.cstep);
        }
        else
        {
            const unsigned int count = in_plane * input_blob.c;
            const unsigned int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
            expanddims_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                src, dst, count, in_plane, input_blob.cstep, out_plane, output_blob.cstep);
        }
    }

    int expanddims_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ExpandDims forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 4u)
            expanddims_launch<unsigned int>(input_blob, output_blob, stream);
        else if (input_blob.elemsize == 2u)
            expanddims_launch<unsigned short>(input_blob, output_blob, stream);
        else
            expanddims_launch<unsigned char>(input_blob, output_blob, stream);

        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ExpandDims forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
