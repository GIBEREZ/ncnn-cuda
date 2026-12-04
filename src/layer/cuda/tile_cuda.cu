// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "tile_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

#include <stdint.h>

namespace ncnn {

namespace {

template<typename T>
__global__ void tile_cuda_copy_kernel(const T* __restrict__ bottom_blob,
                                      T* __restrict__ top_blob,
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
    top_blob[dst_index] = bottom_blob[src_index];
}

template<typename T>
__global__ void tile_cuda_copy_flat_kernel(const T* __restrict__ bottom_blob,
                                           T* __restrict__ top_blob,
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
    top_blob[dst_index] = bottom_blob[src_index];
}

bool tile_cuda_use_vector(const CudaMat& bottom_blob, const CudaMat& top_blob)
{
    return bottom_blob.w % 4 == 0
           && top_blob.w % 4 == 0
           && bottom_blob.cstep % 4 == 0
           && top_blob.cstep % 4 == 0
           && ((uintptr_t)bottom_blob.gpu_data & 15) == 0
           && ((uintptr_t)top_blob.gpu_data & 15) == 0;
}

template<typename T>
int tile_cuda_launch(const CudaMat& bottom_blob, CudaMat& top_blob, int repeat_w, int repeat_h, int repeat_d)
{
    const int vector_width = sizeof(T) / sizeof(float);
    const int in_w = bottom_blob.w / vector_width;
    const int out_w = top_blob.w / vector_width;
    const size_t in_cstep = bottom_blob.cstep / vector_width;
    const size_t out_cstep = top_blob.cstep / vector_width;

    const int threads = 256;
    const int blocks_x = (out_w + threads - 1) / threads;
    const int rows = top_blob.d * top_blob.h;

    const T* src = static_cast<const T*>(bottom_blob.gpu_data);
    T* dst = static_cast<T*>(top_blob.gpu_data);

    // clang-format off
    if (rows <= 65535 && bottom_blob.c <= 65535)
    {
        const dim3 block(threads);
        const dim3 grid(blocks_x, rows, bottom_blob.c);
        tile_cuda_copy_kernel<T><<<grid, block>>>(src, dst,
                                                  in_w, bottom_blob.h, bottom_blob.d, in_cstep,
                                                  out_w, top_blob.h, top_blob.d, out_cstep,
                                                  repeat_w, repeat_h, repeat_d);
    }
    else
    {
        const size_t total = (size_t)out_w * top_blob.h * top_blob.d * bottom_blob.c;
        const int blocks = (int)((total + threads - 1) / threads);
        tile_cuda_copy_flat_kernel<T><<<blocks, threads>>>(src, dst,
                                                           in_w, bottom_blob.h, bottom_blob.d, in_cstep,
                                                           out_w, top_blob.h, top_blob.d, bottom_blob.c, out_cstep,
                                                           repeat_w, repeat_h, repeat_d, total);
    }
    // clang-format on

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace

int tile_cuda(const CudaMat& bottom_blob, CudaMat& top_blob, int repeat_w, int repeat_h, int repeat_d, int repeat_c)
{
    if (bottom_blob.gpu_data == 0 || top_blob.gpu_data == 0)
        return -1;

    int ret;
    if (tile_cuda_use_vector(bottom_blob, top_blob))
        ret = tile_cuda_launch<float4>(bottom_blob, top_blob, repeat_w, repeat_h, repeat_d);
    else
        ret = tile_cuda_launch<float>(bottom_blob, top_blob, repeat_w, repeat_h, repeat_d);

    if (ret != 0)
        return ret;

    if (repeat_c > 1)
    {
        const size_t group_bytes = (size_t)bottom_blob.c * top_blob.cstep * sizeof(float);
        float* dst = static_cast<float*>(top_blob.gpu_data);
        for (int p = 1; p < repeat_c; p++)
        {
            float* dst_group = dst + (size_t)p * bottom_blob.c * top_blob.cstep;
            if (cudaMemcpyAsync(dst_group, dst, group_bytes, cudaMemcpyDeviceToDevice, 0) != cudaSuccess)
                return -1;
        }
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace ncnn

#endif // NCNN_CUDA
