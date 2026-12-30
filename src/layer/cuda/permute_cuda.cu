// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "permute_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

// Both widths are contiguous. The other axes select independent matrices.
// Use padded 32-bit words in shared memory also for byte and 16-bit storage.
template<typename T>
static __device__ __forceinline__ void permute_transpose_tile(const T* __restrict__ src, T* __restrict__ dst,
                                                              unsigned w, unsigned h, unsigned tx, unsigned ty,
                                                              size_t in_row, size_t out_row)
{
    __shared__ unsigned tile[32][33];
    const unsigned x = tx * 32 + threadIdx.x;
    const unsigned y = ty * 32 + threadIdx.y;
#pragma unroll
    for (unsigned i = 0; i < 32; i += 8)
    {
        if (x < w && y + i < h)
            tile[threadIdx.y + i][threadIdx.x] = src[(y + i) * in_row + x];
    }
    __syncthreads();

    const unsigned out_x = ty * 32 + threadIdx.x;
    const unsigned out_y = tx * 32 + threadIdx.y;
#pragma unroll
    for (unsigned i = 0; i < 32; i += 8)
    {
        if (out_x < h && out_y + i < w)
            dst[(out_y + i) * out_row + out_x] = (T)tile[threadIdx.x][threadIdx.y + i];
    }
}

template<typename T>
static __global__ void permute_transpose_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                                unsigned w, unsigned h, unsigned tiles_x, unsigned tiles_y,
                                                size_t in_row, size_t out_row, size_t in_plane, size_t out_plane)
{
    unsigned tx = blockIdx.x;
    unsigned ty = blockIdx.y;
    unsigned plane = blockIdx.z;
    if (gridDim.x != tiles_x)
    {
        // Flatten only when a dimension exceeds the CUDA grid y/z limit.
        const unsigned row = blockIdx.x / tiles_x;
        tx = blockIdx.x % tiles_x;
        ty = row % tiles_y;
        plane = row / tiles_y;
    }
    src += plane * in_plane;
    dst += plane * out_plane;

    permute_transpose_tile(src, dst, w, h, tx, ty, in_row, out_row);
}

static int check_permute_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess)
        return 0;

    NCNN_LOGE("  *  CUDA Permute forward failed  kernel launch failed  %s", cudaGetErrorString(err));
    return -1;
}

template<typename T>
static int launch_permute_transpose(const CudaMat& input, CudaMat& output, int out_width_axis, int out_height_axis, cudaStream_t stream)
{
    // In 2D/3D the exchanged axis can be either a row or a channel.
    const bool read_channels = out_width_axis == 2;
    const bool write_channels = out_height_axis != 0;
    const size_t in_row = read_channels ? input.cstep : input.w;
    const size_t in_plane = read_channels ? input.w : input.cstep;
    const size_t out_row = write_channels ? output.cstep : output.w;
    const size_t out_plane = write_channels ? output.w : output.cstep;
    unsigned w = input.w;
    unsigned h = output.w;
    unsigned planes = read_channels ? input.h : input.c;
    // A gap-free CWH output makes the whole input spatial plane one row.
    // Likewise, a gap-free WHC input can flatten its H and C axes for HCW.
    if (read_channels && !write_channels && output.cstep == (size_t)output.w * output.h)
    {
        w *= planes;
        planes = 1;
    }
    else if (!read_channels && write_channels && input.cstep == (size_t)input.w * input.h)
    {
        h *= planes;
        planes = 1;
    }
    const unsigned tiles_x = (w + 31) / 32;
    const unsigned tiles_y = (h + 31) / 32;
    const dim3 threads_per_block(32, 8);
    const dim3 blocks_per_grid = tiles_y > 65535 || planes > 65535
                                    ? dim3(tiles_x * tiles_y * planes)
                                    : dim3(tiles_x, tiles_y, planes);
    permute_transpose_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const T*>(input.gpu_data), static_cast<T*>(output.gpu_data),
        w, h, tiles_x, tiles_y, in_row, out_row, in_plane, out_plane);
    return check_permute_launch();
}

__global__ void permute_3d_chw_kernel(const float* __restrict__ bottom,
                                      float* __restrict__ top,
                                      int in_w,
                                      int in_h,
                                      int in_c,
                                      size_t in_cstep,
                                      size_t out_cstep)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int w_begin = blockIdx.z * 8;

    if (x >= in_c || y >= in_h)
        return;

    const float* src = bottom + x * in_cstep + (size_t)y * in_w + w_begin;
    float* dst = top + (size_t)w_begin * out_cstep + (size_t)y * in_c + x;

#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const int w = w_begin + i;
        if (w < in_w)
            dst[i * out_cstep] = src[i];
    }
}

__global__ void permute_3d_chw_vec4_kernel(const float* __restrict__ bottom,
                                           float* __restrict__ top,
                                           int in_w,
                                           int in_h,
                                           int in_c,
                                           size_t in_cstep,
                                           size_t out_cstep)
{
    const int c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int w_begin = blockIdx.z * 8;

    if (c4 >= in_c / 4 || y >= in_h)
        return;

    const int c = c4 * 4;
    const bool full_tile = w_begin + 7 < in_w;

    if (full_tile && in_w % 4 == 0)
    {
        const float4* p0 = reinterpret_cast<const float4*>(bottom + (c + 0) * in_cstep + (size_t)y * in_w + w_begin);
        const float4* p1 = reinterpret_cast<const float4*>(bottom + (c + 1) * in_cstep + (size_t)y * in_w + w_begin);
        const float4* p2 = reinterpret_cast<const float4*>(bottom + (c + 2) * in_cstep + (size_t)y * in_w + w_begin);
        const float4* p3 = reinterpret_cast<const float4*>(bottom + (c + 3) * in_cstep + (size_t)y * in_w + w_begin);

        const float4 a0 = p0[0];
        const float4 a1 = p1[0];
        const float4 a2 = p2[0];
        const float4 a3 = p3[0];
        const float4 b0 = p0[1];
        const float4 b1 = p1[1];
        const float4 b2 = p2[1];
        const float4 b3 = p3[1];

        float* dst = top + (size_t)w_begin * out_cstep + (size_t)y * in_c + c;
        *reinterpret_cast<float4*>(dst + 0 * out_cstep) = make_float4(a0.x, a1.x, a2.x, a3.x);
        *reinterpret_cast<float4*>(dst + 1 * out_cstep) = make_float4(a0.y, a1.y, a2.y, a3.y);
        *reinterpret_cast<float4*>(dst + 2 * out_cstep) = make_float4(a0.z, a1.z, a2.z, a3.z);
        *reinterpret_cast<float4*>(dst + 3 * out_cstep) = make_float4(a0.w, a1.w, a2.w, a3.w);
        *reinterpret_cast<float4*>(dst + 4 * out_cstep) = make_float4(b0.x, b1.x, b2.x, b3.x);
        *reinterpret_cast<float4*>(dst + 5 * out_cstep) = make_float4(b0.y, b1.y, b2.y, b3.y);
        *reinterpret_cast<float4*>(dst + 6 * out_cstep) = make_float4(b0.z, b1.z, b2.z, b3.z);
        *reinterpret_cast<float4*>(dst + 7 * out_cstep) = make_float4(b0.w, b1.w, b2.w, b3.w);
        return;
    }

    for (int i = 0; i < 4; i++)
    {
        const int w = w_begin + i;
        if (w < in_w)
        {
            float4 v;
            v.x = bottom[(c + 0) * in_cstep + (size_t)y * in_w + w];
            v.y = bottom[(c + 1) * in_cstep + (size_t)y * in_w + w];
            v.z = bottom[(c + 2) * in_cstep + (size_t)y * in_w + w];
            v.w = bottom[(c + 3) * in_cstep + (size_t)y * in_w + w];
            *reinterpret_cast<float4*>(top + (size_t)w * out_cstep + (size_t)y * in_c + c) = v;
        }
    }
}

// Order 2 exchanges rows and channels. Map both axes to the grid so the
// lanes of a warp can copy aligned vectors without dividing a linear index.
static __global__ void permute_row_vectors_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                                                  unsigned w, unsigned c, size_t in_cstep, size_t out_cstep)
{
    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned channel = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || channel >= c)
        return;

    const unsigned y = blockIdx.z;
    dst[y * out_cstep + channel * w + x] = src[channel * in_cstep + y * w + x];
}

static bool vector_rows_aligned(const CudaMat& input, const CudaMat& output)
{
    const size_t lanes = 16 / input.elemsize;
    return input.w % lanes == 0 && input.cstep % lanes == 0 && output.cstep % lanes == 0
           && ((reinterpret_cast<uintptr_t>(input.gpu_data) | reinterpret_cast<uintptr_t>(output.gpu_data)) & 15) == 0;
}

static int permute_contiguous_rows(const CudaMat& input, CudaMat& output, cudaStream_t stream)
{
    const int lanes = 16 / (int)input.elemsize;
    const int w = input.w / lanes;
    const dim3 threads_per_block = w <= 16 ? dim3(16, 8) : dim3(32, 4);
    const dim3 blocks_per_grid((w + threads_per_block.x - 1) / threads_per_block.x,
                               (input.c + threads_per_block.y - 1) / threads_per_block.y, input.h);
    permute_row_vectors_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const uint4*>(input.gpu_data), static_cast<uint4*>(output.gpu_data),
        w, input.c, input.cstep / lanes, output.cstep / lanes);
    return check_permute_launch();
}

// Fallback for narrow tensors, unaligned rows and large grid dimensions.
template<typename T>
static __global__ void permute_words_kernel(const T* src, T* dst,
                                            int w, int h, int d, int count, size_t cstep,
                                            size_t sx, size_t sy, size_t sz, size_t sc)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned)count)
        return;
    const int x = i % w;
    const int row = i / w;
    const int y = row % h;
    const int slab = row / h;
    const int z = slab % d;
    const int c = slab / d;
    dst[c * cstep + ((size_t)z * h + y) * w + x] = src[x * sx + y * sy + z * sz + c * sc];
}

// A 4D permutation fixes two outer coordinates per block. When width
// moves, transpose the matrix spanned by the input and output widths.
// Otherwise copy contiguous rows using the permuted source row stride.
template<typename T, bool TRANSPOSE>
static __global__ void permute_matrix_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                              unsigned w, unsigned h, unsigned tiles_x,
                                              size_t in_row, size_t out_row, size_t in_u, size_t in_v,
                                              size_t out_u, size_t out_v)
{
    src += blockIdx.y * in_u + blockIdx.z * in_v;
    dst += blockIdx.y * out_u + blockIdx.z * out_v;
    const unsigned tx = tiles_x == 1 ? 0 : blockIdx.x % tiles_x;
    const unsigned ty = tiles_x == 1 ? blockIdx.x : blockIdx.x / tiles_x;

    if constexpr (TRANSPOSE)
    {
        permute_transpose_tile(src, dst, w, h, tx, ty, in_row, out_row);
    }
    else
    {
        const unsigned x = tx * 32 + threadIdx.x;
        const unsigned y = ty * 32 + threadIdx.y;
#pragma unroll
        for (unsigned i = 0; i < 32; i += 8)
        {
            if (x < w && y + i < h)
                dst[(y + i) * out_row + x] = src[(y + i) * in_row + x];
        }
    }
}

template<typename T>
static int launch_permute(const CudaMat& input, CudaMat& output, const int* axes, cudaStream_t stream)
{
    const T* src = static_cast<const T*>(input.gpu_data);
    T* dst = static_cast<T*>(output.gpu_data);
    if (sizeof(T) == 4 && input.dims == 2 && (input.w == 1 || input.h == 1))
    {
        const size_t bytes = (size_t)input.w * input.h * sizeof(T);
        const cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess)
            NCNN_LOGE("  *  CUDA Permute forward failed  cudaMemcpyAsync failed  %s", cudaGetErrorString(err));
        return err == cudaSuccess ? 0 : -1;
    }

    if (input.dims == 3 && axes[0] == 0 && axes[1] == 2
        && input.h <= 65535 && input.c <= 4 * 65535 && vector_rows_aligned(input, output))
        return permute_contiguous_rows(input, output, stream);

    // Retain the register transpose for short FP32 CHW rows.
    if (sizeof(T) == 4 && input.dims == 3 && axes[0] == 2 && axes[1] == 1)
    {
        if (input.c % 4 == 0 && input.w >= 8 && vector_rows_aligned(input, output)
            && input.h <= 32 * 65535 && input.w <= 8 * 65535)
        {
            const dim3 block(8, 32);
            const dim3 grid(((input.c / 4) + block.x - 1) / block.x,
                            (input.h + block.y - 1) / block.y,
                            (input.w + 7) / 8);

            permute_3d_chw_vec4_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(input.gpu_data),
                static_cast<float*>(output.gpu_data),
                input.w,
                input.h,
                input.c,
                input.cstep,
                output.cstep);

            return check_permute_launch();
        }

        if (input.w <= 128 && input.h <= 8 * 65535)
        {
            const dim3 block(32, 8);
            const dim3 grid((input.c + block.x - 1) / block.x,
                            (input.h + block.y - 1) / block.y,
                            (input.w + 7) / 8);

            permute_3d_chw_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(input.gpu_data),
                static_cast<float*>(output.gpu_data),
                input.w,
                input.h,
                input.c,
                input.cstep,
                output.cstep);

            return check_permute_launch();
        }
    }

    if (input.dims <= 3 && axes[0] != 0 && input.w >= 8 && output.w >= 8)
        return launch_permute_transpose<T>(input, output, axes[0], axes[1], stream);

    const size_t strides[] = {1u, (size_t)input.w, input.dims == 3 ? input.cstep : (size_t)input.w * input.h, input.cstep};
    if (input.dims == 4)
    {
        const int shape[] = {output.w, output.h, output.d, output.c};
        const size_t out_strides[] = {1u, (size_t)output.w, (size_t)output.w * output.h, output.cstep};
        const bool transpose = axes[0] != 0;
        // r is the output axis containing input width, or the row axis if
        // width stays in place. u and v are the remaining output axes.
        const int r = axes[3] == 0 ? 3 : axes[2] == 0 ? 2 : 1;
        const int u = r == 1 ? 2 : 1;
        const int v = r == 3 ? 2 : 3;
        if (shape[u] <= 65535 && shape[v] <= 65535)
        {
            const unsigned w = input.w;
            const unsigned h = transpose ? output.w : output.h;
            const unsigned tiles_x = (w + 31) / 32;
            const unsigned tiles_y = (h + 31) / 32;
            const dim3 threads_per_block(32, 8);
            const dim3 blocks_per_grid(tiles_x * tiles_y, shape[u], shape[v]);
            if (transpose)
                permute_matrix_kernel<T, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    src, dst, w, h, tiles_x, strides[axes[0]], out_strides[r],
                    strides[axes[u]], strides[axes[v]], out_strides[u], out_strides[v]);
            else
                permute_matrix_kernel<T, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    src, dst, w, h, tiles_x, strides[axes[1]], out_strides[1],
                    strides[axes[u]], strides[axes[v]], out_strides[u], out_strides[v]);
            return check_permute_launch();
        }
    }

    const size_t sz = input.dims == 4 ? strides[axes[2]] : 0;
    const size_t sc = input.dims >= 3 ? strides[axes[input.dims - 1]] : 0;
    const int count = output.w * output.h * output.d * output.c;
    permute_words_kernel<<<1 + (count - 1) / 256, 256, 0, stream>>>(
        src, dst, output.w, output.h, output.d, count, output.cstep, strides[axes[0]], strides[axes[1]], sz, sc);
    return check_permute_launch();
}

int permute_cuda(const CudaMat& input_blob, CudaMat& output_blob, const int* axes, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Permute forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (input_blob.elemsize == 1u)
        return launch_permute<unsigned char>(input_blob, output_blob, axes, stream);
    if (input_blob.elemsize == 2u)
        return launch_permute<unsigned short>(input_blob, output_blob, axes, stream);

    return launch_permute<unsigned>(input_blob, output_blob, axes, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
