// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "crop_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

namespace {

__global__ void crop_3d_kernel(const float* __restrict__ bottom_blob,
                               float* __restrict__ top_blob,
                               int in_w,
                               int in_h,
                               size_t in_cstep,
                               int out_w,
                               int out_h,
                               size_t out_cstep,
                               int woffset,
                               int hoffset,
                               int coffset)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int q = blockIdx.z;
    if (x >= out_w || y >= out_h)
        return;

    const size_t src_index = ((size_t)coffset + q) * in_cstep + (size_t)(hoffset + y) * in_w + woffset + x;
    const size_t dst_index = q * out_cstep + (size_t)y * out_w + x;
    top_blob[dst_index] = bottom_blob[src_index];
}

__global__ void crop_3d_vec4_kernel(const float* __restrict__ bottom_blob,
                                    float* __restrict__ top_blob,
                                    int in_w,
                                    int out_h,
                                    size_t in_cstep,
                                    int out_w_vectors,
                                    size_t out_cstep,
                                    int woffset,
                                    int hoffset,
                                    int coffset)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int q = blockIdx.z;
    if (x >= out_w_vectors || y >= out_h)
        return;

    const size_t src_index = ((size_t)coffset + q) * in_cstep + (size_t)(hoffset + y) * in_w + woffset + (size_t)x * 4;
    const size_t dst_index = q * out_cstep + (size_t)y * out_w_vectors * 4 + (size_t)x * 4;
    reinterpret_cast<float4*>(top_blob + dst_index)[0] = reinterpret_cast<const float4*>(bottom_blob + src_index)[0];
}

__global__ void crop_4d_kernel(const float* __restrict__ bottom_blob,
                               float* __restrict__ top_blob,
                               int in_w,
                               int in_h,
                               size_t in_cstep,
                               int out_w,
                               int out_h,
                               int out_d,
                               int out_c,
                               size_t out_cstep,
                               int woffset,
                               int hoffset,
                               int doffset,
                               int coffset)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int qz = blockIdx.z;
    if (x >= out_w || y >= out_h || qz >= out_c * out_d)
        return;

    const int q = qz / out_d;
    const int z = qz - q * out_d;
    const size_t src_index = ((size_t)coffset + q) * in_cstep
                             + (size_t)(doffset + z) * in_h * in_w
                             + (size_t)(hoffset + y) * in_w
                             + woffset + x;
    const size_t dst_index = q * out_cstep
                             + (size_t)z * out_h * out_w
                             + (size_t)y * out_w
                             + x;
    top_blob[dst_index] = bottom_blob[src_index];
}

__global__ void crop_4d_vec4_kernel(const float* __restrict__ bottom_blob,
                                    float* __restrict__ top_blob,
                                    int in_w,
                                    int in_h,
                                    size_t in_cstep,
                                    int out_w_vectors,
                                    int out_h,
                                    int out_d,
                                    size_t out_cstep,
                                    int woffset,
                                    int hoffset,
                                    int doffset,
                                    int coffset)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int qz = blockIdx.z;
    const int q = qz / out_d;
    const int z = qz - q * out_d;
    if (x >= out_w_vectors || y >= out_h)
        return;

    const size_t src_index = ((size_t)coffset + q) * in_cstep
                             + (size_t)(doffset + z) * in_h * in_w
                             + (size_t)(hoffset + y) * in_w
                             + woffset + (size_t)x * 4;
    const size_t dst_index = q * out_cstep
                             + (size_t)z * out_h * out_w_vectors * 4
                             + (size_t)y * out_w_vectors * 4
                             + (size_t)x * 4;
    reinterpret_cast<float4*>(top_blob + dst_index)[0] = reinterpret_cast<const float4*>(bottom_blob + src_index)[0];
}

__global__ void crop_3d_flat_kernel(const float* __restrict__ bottom_blob,
                                    float* __restrict__ top_blob,
                                    int in_w,
                                    int in_h,
                                    size_t in_cstep,
                                    int out_w,
                                    int out_h,
                                    size_t out_cstep,
                                    int woffset,
                                    int hoffset,
                                    int coffset,
                                    size_t total)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    size_t remainder = index;
    const int x = (int)(remainder % out_w);
    remainder /= out_w;
    const int y = (int)(remainder % out_h);
    const int q = (int)(remainder / out_h);

    const size_t src_index = ((size_t)coffset + q) * in_cstep + (size_t)(hoffset + y) * in_w + woffset + x;
    top_blob[index + (size_t)q * (out_cstep - (size_t)out_w * out_h)] = bottom_blob[src_index];
}

__global__ void crop_4d_flat_kernel(const float* __restrict__ bottom_blob,
                                    float* __restrict__ top_blob,
                                    int in_w,
                                    int in_h,
                                    size_t in_cstep,
                                    int out_w,
                                    int out_h,
                                    int out_d,
                                    size_t out_cstep,
                                    int woffset,
                                    int hoffset,
                                    int doffset,
                                    int coffset,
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
    const int z = (int)(remainder % out_d);
    const int q = (int)(remainder / out_d);

    const size_t src_index = ((size_t)coffset + q) * in_cstep
                             + (size_t)(doffset + z) * in_h * in_w
                             + (size_t)(hoffset + y) * in_w
                             + woffset + x;
    const size_t dst_index = (size_t)q * out_cstep
                             + (size_t)z * out_h * out_w
                             + (size_t)y * out_w
                             + x;
    top_blob[dst_index] = bottom_blob[src_index];
}

const char* cuda_error_message(cudaError_t err)
{
    return cudaGetErrorString(err);
}

} // namespace

int crop_cuda(const CudaMat& bottom_blob, CudaMat& top_blob, int woffset, int hoffset, int doffset, int coffset)
{
    const int dims = bottom_blob.dims;
    const int in_w = bottom_blob.w;
    const int in_h = bottom_blob.h;
    const int out_w = top_blob.w;
    const int out_h = top_blob.h;
    const int out_d = top_blob.d;
    const int out_c = top_blob.c;

    const float* src = static_cast<const float*>(bottom_blob.gpu_data);
    float* dst = static_cast<float*>(top_blob.gpu_data);
    if (!src || !dst)
        return -1;

    if (dims == 1)
    {
        const cudaError_t err = cudaMemcpyAsync(dst, src + woffset, (size_t)out_w * sizeof(float), cudaMemcpyDeviceToDevice, 0);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  Crop forward error: cudaMemcpyAsync failed: %s", cuda_error_message(err));
            return -1;
        }
    }
    else if (dims == 2)
    {
        cudaError_t err;
        if (woffset == 0 && out_w == in_w)
        {
            err = cudaMemcpyAsync(dst, src + (size_t)hoffset * in_w, (size_t)out_w * out_h * sizeof(float), cudaMemcpyDeviceToDevice, 0);
        }
        else
        {
            err = cudaMemcpy2DAsync(dst, (size_t)out_w * sizeof(float),
                                    src + (size_t)hoffset * in_w + woffset, (size_t)in_w * sizeof(float),
                                    (size_t)out_w * sizeof(float), out_h,
                                    cudaMemcpyDeviceToDevice, 0);
        }
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  Crop forward error: CUDA 2D copy failed: %s", cuda_error_message(err));
            return -1;
        }
    }
    else if (dims == 3)
    {
        if (woffset == 0 && out_w == in_w)
        {
            const size_t bytes = (size_t)out_w * out_h * sizeof(float);
            for (int q = 0; q < out_c; q++)
            {
                const float* src_channel = src + ((size_t)coffset + q) * bottom_blob.cstep + (size_t)hoffset * in_w;
                float* dst_channel = dst + (size_t)q * top_blob.cstep;
                const cudaError_t err = cudaMemcpyAsync(dst_channel, src_channel, bytes, cudaMemcpyDeviceToDevice, 0);
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  Crop forward error: CUDA channel copy failed: %s", cuda_error_message(err));
                    return -1;
                }
            }
        }
        else
        {
            if (out_w % 4 == 0 && woffset % 4 == 0 && in_w % 4 == 0 && out_c <= 65535)
            {
                const int out_w_vectors = out_w / 4;
                const dim3 block(32, 8);
                const dim3 grid((out_w_vectors + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, out_c);
                crop_3d_vec4_kernel<<<grid, block>>>(src, dst, in_w, out_h, bottom_blob.cstep, out_w_vectors,
                                                      top_blob.cstep, woffset, hoffset, coffset);
            }
            else if (out_c <= 65535)
            {
                const dim3 block(32, 8);
                const dim3 grid((out_w + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, out_c);
                crop_3d_kernel<<<grid, block>>>(src, dst, in_w, in_h, bottom_blob.cstep, out_w, out_h, top_blob.cstep,
                                                woffset, hoffset, coffset);
            }
            else
            {
                const size_t total = (size_t)out_w * out_h * out_c;
                const int threads = 256;
                const int blocks = (int)((total + threads - 1) / threads);
                crop_3d_flat_kernel<<<blocks, threads>>>(src, dst, in_w, in_h, bottom_blob.cstep, out_w, out_h,
                                                          top_blob.cstep, woffset, hoffset, coffset, total);
            }
        }
    }
    else if (dims == 4)
    {
        if (woffset == 0 && out_w == in_w)
        {
            const size_t bytes = (size_t)out_w * out_h * sizeof(float);
            for (int q = 0; q < out_c; q++)
            {
                for (int z = 0; z < out_d; z++)
                {
                    const float* src_plane = src + ((size_t)coffset + q) * bottom_blob.cstep
                                             + (size_t)(doffset + z) * in_h * in_w
                                             + (size_t)hoffset * in_w;
                    float* dst_plane = dst + (size_t)q * top_blob.cstep + (size_t)z * out_h * out_w;
                    const cudaError_t err = cudaMemcpyAsync(dst_plane, src_plane, bytes, cudaMemcpyDeviceToDevice, 0);
                    if (err != cudaSuccess)
                    {
                        NCNN_LOGE("  *  Crop forward error: CUDA depth copy failed: %s", cuda_error_message(err));
                        return -1;
                    }
                }
            }
        }
        else
        {
            const size_t qz_count = (size_t)out_c * out_d;
            if (out_w % 4 == 0 && woffset % 4 == 0 && in_w % 4 == 0 && qz_count <= 65535)
            {
                const int out_w_vectors = out_w / 4;
                const dim3 block(32, 8);
                const dim3 grid((out_w_vectors + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, (int)qz_count);
                crop_4d_vec4_kernel<<<grid, block>>>(src, dst, in_w, in_h, bottom_blob.cstep, out_w_vectors, out_h, out_d,
                                                      top_blob.cstep, woffset, hoffset, doffset, coffset);
            }
            else if (qz_count <= 65535)
            {
                const dim3 block(32, 8);
                const dim3 grid((out_w + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, (int)qz_count);
                crop_4d_kernel<<<grid, block>>>(src, dst, in_w, in_h, bottom_blob.cstep, out_w, out_h, out_d, out_c, top_blob.cstep,
                                                woffset, hoffset, doffset, coffset);
            }
            else
            {
                const size_t total = (size_t)out_w * out_h * out_d * out_c;
                const int threads = 256;
                const int blocks = (int)((total + threads - 1) / threads);
                crop_4d_flat_kernel<<<blocks, threads>>>(src, dst, in_w, in_h, bottom_blob.cstep, out_w, out_h, out_d,
                                                          top_blob.cstep, woffset, hoffset, doffset, coffset, total);
            }
        }
    }
    else
    {
        return -1;
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  Crop forward error: CUDA kernel launch failed: %s", cuda_error_message(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
