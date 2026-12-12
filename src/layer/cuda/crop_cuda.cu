// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "crop_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

namespace {

template<typename T>
__global__ void crop_contiguous_kernel(const T* __restrict__ src, T* __restrict__ dst, unsigned int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = src[i];
}

// For a full-width crop each retained plane is one contiguous run of rows.
template<typename T>
__global__ void crop_channel_rows_kernel(const T* __restrict__ src,
                                         T* __restrict__ dst,
                                         size_t in_cstep, size_t out_cstep,
                                         int plane_size, int skipped_rows_size, int channel_size)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned int)channel_size)
        return;

    const size_t q = blockIdx.y;
    const size_t z = i / (unsigned int)plane_size;
    dst[q * out_cstep + i] = src[q * in_cstep + i + z * skipped_rows_size];
}

template<typename T>
__global__ void crop_3d_kernel(const T* __restrict__ input_blob,
                               T* __restrict__ output_blob,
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
    output_blob[dst_index] = input_blob[src_index];
}

template<typename T, typename V>
__global__ void crop_3d_vec4_kernel(const T* __restrict__ input_blob,
                                    T* __restrict__ output_blob,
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
    reinterpret_cast<V*>(output_blob + dst_index)[0] = reinterpret_cast<const V*>(input_blob + src_index)[0];
}

template<typename T>
__global__ void crop_4d_kernel(const T* __restrict__ input_blob,
                               T* __restrict__ output_blob,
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
    output_blob[dst_index] = input_blob[src_index];
}

template<typename T, typename V>
__global__ void crop_4d_vec4_kernel(const T* __restrict__ input_blob,
                                    T* __restrict__ output_blob,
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
    reinterpret_cast<V*>(output_blob + dst_index)[0] = reinterpret_cast<const V*>(input_blob + src_index)[0];
}

template<typename T>
__global__ void crop_3d_flat_kernel(const T* __restrict__ input_blob,
                                    T* __restrict__ output_blob,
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
    output_blob[index + (size_t)q * (out_cstep - (size_t)out_w * out_h)] = input_blob[src_index];
}

template<typename T>
__global__ void crop_4d_flat_kernel(const T* __restrict__ input_blob,
                                    T* __restrict__ output_blob,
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
    output_blob[dst_index] = input_blob[src_index];
}

template<typename T, typename V>
int copy_crop(const CudaMat& input_blob, CudaMat& output_blob, int woffset, int hoffset, int doffset, int coffset)
{
    const int dims = input_blob.dims;
    const int in_w = input_blob.w;
    const int in_h = input_blob.h;
    const int out_w = output_blob.w;
    const int out_h = output_blob.h;
    const int out_d = output_blob.d;
    const int out_c = output_blob.c;

    const T* src = static_cast<const T*>(input_blob.gpu_data);
    T* dst = static_cast<T*>(output_blob.gpu_data);
    if (!src || !dst)
    {
        NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  missing device data");
        return -1;
    }

    const dim3 block(32, 8);
    const size_t planes = (size_t)out_c * out_d;
    const bool tiled = planes <= 65535 && (unsigned int)out_h <= 65535 * block.y;
    const bool aligned_rows = out_w % 4 == 0 && woffset % 4 == 0 && in_w % 4 == 0;

    if (dims == 1)
    {
        const cudaError_t err = cudaMemcpyAsync(dst, src + woffset, (size_t)out_w * sizeof(T), cudaMemcpyDeviceToDevice, 0);
        if (err != cudaSuccess)
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  cudaMemcpyAsync failed: %s", cudaGetErrorString(err));
            return -1;
        }
    }
    else if (dims == 2)
    {
        cudaError_t err;
        if (woffset == 0 && out_w == in_w)
        {
            err = cudaMemcpyAsync(dst, src + (size_t)hoffset * in_w, (size_t)out_w * out_h * sizeof(T), cudaMemcpyDeviceToDevice, 0);
        }
        else
        {
            err = cudaMemcpy2DAsync(dst, (size_t)out_w * sizeof(T),
                                    src + (size_t)hoffset * in_w + woffset, (size_t)in_w * sizeof(T),
                                    (size_t)out_w * sizeof(T), out_h,
                                    cudaMemcpyDeviceToDevice, 0);
        }
        if (err != cudaSuccess)
        {
            NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  CUDA 2D copy failed: %s", cudaGetErrorString(err));
            return -1;
        }
    }
    else if (out_w == in_w && out_h == in_h && out_d == input_blob.d && input_blob.cstep == output_blob.cstep)
    {
        // Copy complete channels together, including any padding between them.
        const unsigned int count = (unsigned int)((size_t)(out_c - 1) * output_blob.cstep + (size_t)out_w * out_h * out_d);
        const T* first = src + (size_t)coffset * input_blob.cstep;
        const unsigned int threads = 128;
        if (count % 4 == 0 && ((uintptr_t)first | (uintptr_t)dst) % sizeof(V) == 0)
        {
            const unsigned int vectors = count / 4;
            crop_contiguous_kernel<<<(vectors + threads - 1) / threads, threads>>>(
                reinterpret_cast<const V*>(first), reinterpret_cast<V*>(dst), vectors);
        }
        else
        {
            crop_contiguous_kernel<<<(count + threads - 1) / threads, threads>>>(first, dst, count);
        }
    }
    else if (out_w == in_w && out_c <= 65535)
    {
        const int plane_size = out_w * out_h;
        const int channel_size = plane_size * out_d;
        const T* first = src + (size_t)coffset * input_blob.cstep
                             + ((size_t)doffset * in_h + hoffset) * in_w;
        const unsigned int threads = 128;
        const dim3 grid(((unsigned int)channel_size + threads - 1) / threads, out_c);
        crop_channel_rows_kernel<<<grid, threads>>>(first, dst, input_blob.cstep, output_blob.cstep,
                                                    plane_size, (in_h - out_h) * in_w, channel_size);
    }
    else if (dims == 3)
    {
        if (tiled && aligned_rows)
        {
            const int out_w_vectors = out_w / 4;
            const dim3 grid((out_w_vectors + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, out_c);
            crop_3d_vec4_kernel<T, V><<<grid, block>>>(src, dst, in_w, out_h, input_blob.cstep, out_w_vectors,
                                                  output_blob.cstep, woffset, hoffset, coffset);
        }
        else if (tiled)
        {
            const dim3 grid((out_w + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, out_c);
            crop_3d_kernel<<<grid, block>>>(src, dst, in_w, in_h, input_blob.cstep, out_w, out_h, output_blob.cstep,
                                            woffset, hoffset, coffset);
        }
        else
        {
            const size_t total = (size_t)out_w * out_h * out_c;
            const int threads = 256;
            const int blocks = (int)((total + threads - 1) / threads);
            crop_3d_flat_kernel<<<blocks, threads>>>(src, dst, in_w, in_h, input_blob.cstep, out_w, out_h,
                                                      output_blob.cstep, woffset, hoffset, coffset, total);
        }
    }
    else if (dims == 4)
    {
        if (tiled && aligned_rows)
        {
            const int out_w_vectors = out_w / 4;
            const dim3 grid((out_w_vectors + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, (int)planes);
            crop_4d_vec4_kernel<T, V><<<grid, block>>>(src, dst, in_w, in_h, input_blob.cstep, out_w_vectors, out_h, out_d,
                                                  output_blob.cstep, woffset, hoffset, doffset, coffset);
        }
        else if (tiled)
        {
            const dim3 grid((out_w + block.x - 1) / block.x, (out_h + block.y - 1) / block.y, (int)planes);
            crop_4d_kernel<<<grid, block>>>(src, dst, in_w, in_h, input_blob.cstep, out_w, out_h, out_d, out_c, output_blob.cstep,
                                            woffset, hoffset, doffset, coffset);
        }
        else
        {
            const size_t total = (size_t)out_w * out_h * out_d * out_c;
            const int threads = 256;
            const int blocks = (int)((total + threads - 1) / threads);
            crop_4d_flat_kernel<<<blocks, threads>>>(src, dst, in_w, in_h, input_blob.cstep, out_w, out_h, out_d,
                                                      output_blob.cstep, woffset, hoffset, doffset, coffset, total);
        }
    }
    else
    {
        NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  unsupported input dimensions");
        return -1;
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_CROP_CUDA_LOG_ERROR("  *  CUDA Crop forward failed  CUDA kernel launch failed: %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace

int crop_cuda(const CudaMat& input, CudaMat& output, int left, int top, int front, int channel)
{
    if (input.elemsize == 2u)
        return copy_crop<unsigned short, ushort4>(input, output, left, top, front, channel);
    if (input.elemsize == 1u)
        return copy_crop<unsigned char, uchar4>(input, output, left, top, front, channel);
    return copy_crop<float, float4>(input, output, left, top, front, channel);
}

} // namespace ncnn

#endif // NCNN_CUDA
