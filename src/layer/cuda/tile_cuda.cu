// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "tile_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

#include <stdint.h>

namespace ncnn {

static int tile_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Tile forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

namespace {

template<typename T>
__global__ void tile_copy_kernel(const T* __restrict__ input_blob,
                                      T* __restrict__ output_blob,
                                      int in_w,
                                      int in_h,
                                      int in_d,
                                      size_t in_cstep,
                                      int out_w,
                                      int out_h,
                                      int out_d,
                                      size_t out_cstep,
                                      int repeat_w,
                                      int repeat_h,
                                      int repeat_d)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= out_w)
        return;

    const int row = blockIdx.y;
    const int q = blockIdx.z;
    const int oz = out_d == 1 ? 0 : row / out_h;
    const int oy = out_d == 1 ? row : row - oz * out_h;

    const int ix = repeat_w == 1 ? x : x % in_w;
    const int iy = repeat_h == 1 ? oy : oy % in_h;
    const int iz = repeat_d == 1 ? oz : oz % in_d;

    const size_t src_index = (size_t)q * in_cstep + (size_t)iz * in_h * in_w + (size_t)iy * in_w + ix;
    const size_t dst_index = (size_t)q * out_cstep + (size_t)oz * out_h * out_w + (size_t)oy * out_w + x;
    output_blob[dst_index] = input_blob[src_index];
}

template<typename T>
__global__ void tile_copy_flat_kernel(const T* __restrict__ input_blob,
                                           T* __restrict__ output_blob,
                                           int in_w,
                                           int in_h,
                                           int in_d,
                                           size_t in_cstep,
                                           int out_w,
                                           int out_h,
                                           int out_d,
                                           int out_c,
                                           size_t out_cstep,
                                           int repeat_w,
                                           int repeat_h,
                                           int repeat_d,
                                           size_t total)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    size_t remainder = index;
    const int x = (int)(remainder % out_w);
    remainder /= out_w;
    const int y = (int)(remainder % out_h);
    remainder /= out_h;
    const int oz = (int)(remainder % out_d);
    const int q = (int)(remainder / out_d);

    const int ix = repeat_w == 1 ? x : x % in_w;
    const int iy = repeat_h == 1 ? y : y % in_h;
    const int iz = repeat_d == 1 ? oz : oz % in_d;

    const size_t src_index = (size_t)q * in_cstep + (size_t)iz * in_h * in_w + (size_t)iy * in_w + ix;
    const size_t dst_index = (size_t)q * out_cstep + (size_t)oz * out_h * out_w + (size_t)y * out_w + x;
    output_blob[dst_index] = input_blob[src_index];
}

bool tile_cuda_use_vector(const CudaMat& input_blob, const CudaMat& output_blob)
{
    return input_blob.w % 4 == 0
           && output_blob.w % 4 == 0
           && input_blob.cstep % 4 == 0
           && output_blob.cstep % 4 == 0
           && ((uintptr_t)input_blob.gpu_data & 15) == 0
           && ((uintptr_t)output_blob.gpu_data & 15) == 0;
}

template<typename T>
int tile_cuda_launch(const CudaMat& input_blob, CudaMat& output_blob, int repeat_w, int repeat_h, int repeat_d)
{
    const int vector_width = (int)(sizeof(T) / input_blob.elemsize);
    const int in_w = input_blob.w / vector_width;
    const int out_w = output_blob.w / vector_width;
    const size_t in_cstep = input_blob.cstep / vector_width;
    const size_t out_cstep = output_blob.cstep / vector_width;

    const int threads_per_block = 256;
    const int blocks_x = (out_w + threads_per_block - 1) / threads_per_block;
    const int rows = output_blob.d * output_blob.h;

    const T* src = static_cast<const T*>(input_blob.gpu_data);
    T* dst = static_cast<T*>(output_blob.gpu_data);

    // clang-format off
    if (rows <= 65535 && input_blob.c <= 65535)
    {
        const dim3 blocks_per_grid(blocks_x, rows, input_blob.c);
        tile_copy_kernel<T><<<blocks_per_grid, threads_per_block>>>(src, dst,
                                                  in_w, input_blob.h, input_blob.d, in_cstep,
                                                  out_w, output_blob.h, output_blob.d, out_cstep,
                                                  repeat_w, repeat_h, repeat_d);
    }
    else
    {
        const size_t total = (size_t)out_w * output_blob.h * output_blob.d * input_blob.c;
        const int blocks_per_grid = (int)((total + threads_per_block - 1) / threads_per_block);
        tile_copy_flat_kernel<T><<<blocks_per_grid, threads_per_block>>>(src, dst,
                                                           in_w, input_blob.h, input_blob.d, in_cstep,
                                                           out_w, output_blob.h, output_blob.d, input_blob.c, out_cstep,
                                                           repeat_w, repeat_h, repeat_d, total);
    }
    // clang-format on

    return tile_check_launch();
}

} // namespace

int tile_cuda(const CudaMat& input_blob, CudaMat& output_blob, int repeat_w, int repeat_h, int repeat_d, int repeat_c)
{
    if (input_blob.gpu_data == 0 || output_blob.gpu_data == 0)
        return -1;

    int ret;
    const bool vectorized = tile_cuda_use_vector(input_blob, output_blob);
    if (input_blob.elemsize == 2u)
    {
        if (vectorized)
            ret = tile_cuda_launch<ushort4>(input_blob, output_blob, repeat_w, repeat_h, repeat_d);
        else
            ret = tile_cuda_launch<unsigned short>(input_blob, output_blob, repeat_w, repeat_h, repeat_d);
    }
    else if (vectorized)
        ret = tile_cuda_launch<float4>(input_blob, output_blob, repeat_w, repeat_h, repeat_d);
    else
        ret = tile_cuda_launch<float>(input_blob, output_blob, repeat_w, repeat_h, repeat_d);

    if (ret != 0)
        return ret;

    if (repeat_c > 1)
    {
        const size_t group_bytes = (size_t)input_blob.c * output_blob.cstep * output_blob.elemsize;
        unsigned char* dst = static_cast<unsigned char*>(output_blob.gpu_data);
        for (int p = 1; p < repeat_c; p++)
        {
            unsigned char* dst_group = dst + (size_t)p * group_bytes;
            const cudaError_t err = cudaMemcpyAsync(dst_group, dst, group_bytes, cudaMemcpyDeviceToDevice, 0);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Tile forward failed  device copy failed  %s", cudaGetErrorString(err));
                return -1;
            }
        }
    }

    return tile_check_launch();
}

} // namespace ncnn

#endif // NCNN_CUDA
