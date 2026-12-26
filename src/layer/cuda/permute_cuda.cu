// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "permute_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

// The input and output width axes span a tile. The third axis selects
// independent planes. Pad 32-bit shared words to avoid bank conflicts.
template<typename T>
static __global__ void permute_transpose_kernel(const T* __restrict__ src, T* __restrict__ dst,
                                                unsigned w, unsigned h, unsigned tiles_x, unsigned tiles_y,
                                                size_t in_row, size_t out_row, size_t in_plane, size_t out_plane)
{
    __shared__ unsigned tile[32][33];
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

static int check_permute_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess)
        return 0;

    NCNN_LOGE("  *  CUDA Permute forward failed  kernel launch failed  %s", cudaGetErrorString(err));
    return -1;
}

template<int DIMS, int ORDER>
__global__ void permute_direct_kernel(const float* __restrict__ bottom,
                                      float* __restrict__ top,
                                      int in_w,
                                      int in_h,
                                      int in_c,
                                      size_t in_cstep,
                                      int out_w,
                                      int out_h,
                                      int out_d,
                                      int out_c,
                                      size_t out_cstep)
{
    const int ow = blockIdx.x * blockDim.x + threadIdx.x;
    const int oh = blockIdx.y * blockDim.y + threadIdx.y;
    const int outer = blockIdx.z;

    if (ow >= out_w || oh >= out_h)
        return;

    int od = 0;
    int oc = 0;
    if (DIMS == 4)
    {
        od = outer % out_d;
        oc = outer / out_d;
    }
    else if (DIMS == 3)
    {
        oc = outer;
    }

    int coordinate[4] = {0, 0, 0, 0};

    if (DIMS == 2)
    {
        constexpr int permutations[2][2] = {
            {0, 1},
            {1, 0}
        };
        coordinate[permutations[ORDER][0]] = ow;
        coordinate[permutations[ORDER][1]] = oh;
    }
    else if (DIMS == 3)
    {
        constexpr int permutations[6][3] = {
            {0, 1, 2},
            {1, 0, 2},
            {0, 2, 1},
            {2, 0, 1},
            {1, 2, 0},
            {2, 1, 0}
        };
        coordinate[permutations[ORDER][0]] = ow;
        coordinate[permutations[ORDER][1]] = oh;
        coordinate[permutations[ORDER][2]] = oc;
    }
    else
    {
        constexpr int permutations[24][4] = {
            {0, 1, 2, 3},
            {1, 0, 2, 3},
            {0, 2, 1, 3},
            {2, 0, 1, 3},
            {1, 2, 0, 3},
            {2, 1, 0, 3},
            {0, 1, 3, 2},
            {1, 0, 3, 2},
            {0, 3, 1, 2},
            {3, 0, 1, 2},
            {1, 3, 0, 2},
            {3, 1, 0, 2},
            {0, 2, 3, 1},
            {2, 0, 3, 1},
            {0, 3, 2, 1},
            {3, 0, 2, 1},
            {2, 3, 0, 1},
            {3, 2, 0, 1},
            {1, 2, 3, 0},
            {2, 1, 3, 0},
            {1, 3, 2, 0},
            {3, 1, 2, 0},
            {2, 3, 1, 0},
            {3, 2, 1, 0}
        };
        coordinate[permutations[ORDER][0]] = ow;
        coordinate[permutations[ORDER][1]] = oh;
        coordinate[permutations[ORDER][2]] = od;
        coordinate[permutations[ORDER][3]] = oc;
    }

    size_t input_offset;
    if (DIMS == 2)
    {
        input_offset = (size_t)coordinate[1] * in_w + coordinate[0];
    }
    else if (DIMS == 3)
    {
        input_offset = coordinate[2] * in_cstep + (size_t)coordinate[1] * in_w + coordinate[0];
    }
    else
    {
        input_offset = coordinate[3] * in_cstep
                       + (size_t)coordinate[2] * in_h * in_w
                       + (size_t)coordinate[1] * in_w
                       + coordinate[0];
    }

    const size_t output_offset = oc * out_cstep
                                 + (size_t)od * out_h * out_w
                                 + (size_t)oh * out_w
                                 + ow;

    top[output_offset] = bottom[input_offset];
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
    const unsigned planes = read_channels ? input.h : input.c;
    const unsigned tiles_x = ((unsigned)input.w + 31) / 32;
    const unsigned tiles_y = ((unsigned)output.w + 31) / 32;
    const dim3 threads_per_block(32, 8);
    const dim3 blocks_per_grid = tiles_y > 65535 || planes > 65535
                                    ? dim3(tiles_x * tiles_y * planes)
                                    : dim3(tiles_x, tiles_y, planes);
    permute_transpose_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const T*>(input.gpu_data), static_cast<T*>(output.gpu_data),
        input.w, output.w, tiles_x, tiles_y, in_row, out_row, in_plane, out_plane);
    return check_permute_launch();
}

__global__ void permute_3d_hcw_kernel(const float* __restrict__ bottom,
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

    if (x >= in_h || y >= in_c)
        return;

    const float* src = bottom + y * in_cstep + (size_t)x * in_w + w_begin;
    float* dst = top + (size_t)w_begin * out_cstep + y * in_h + x;

#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const int w = w_begin + i;
        if (w < in_w)
            dst[i * out_cstep] = src[i];
    }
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

__global__ void permute_4d_hdwc_kernel(const float* __restrict__ bottom,
                                       float* __restrict__ top,
                                       int in_w,
                                       int in_h,
                                       int in_d,
                                       int in_c,
                                       size_t in_cstep,
                                       size_t out_cstep)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= in_h || y >= in_d)
        return;

    const int w_tiles = (in_w + 7) / 8;
    const int c = blockIdx.z / w_tiles;
    const int w_begin = (blockIdx.z % w_tiles) * 8;

    const float* src = bottom + c * in_cstep + (size_t)y * in_h * in_w + (size_t)x * in_w + w_begin;
    float* dst = top + c * out_cstep + (size_t)w_begin * in_d * in_h + y * in_h + x;

#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const int w = w_begin + i;
        if (w < in_w)
            dst[i * in_d * in_h] = src[i];
    }
}

template<int DIMS, int ORDER>
static int launch_permute_direct(const CudaMat& input_blob, CudaMat& output_blob, cudaStream_t stream)
{
    const dim3 block(32, 8);
    const dim3 grid((output_blob.w + block.x - 1) / block.x,
                    (output_blob.h + block.y - 1) / block.y,
                    output_blob.d * output_blob.c);

    permute_direct_kernel<DIMS, ORDER><<<grid, block, 0, stream>>>(
        static_cast<const float*>(input_blob.gpu_data),
        static_cast<float*>(output_blob.gpu_data),
        input_blob.w,
        input_blob.h,
        input_blob.c,
        input_blob.cstep,
        output_blob.w,
        output_blob.h,
        output_blob.d,
        output_blob.c,
        output_blob.cstep);

    return check_permute_launch();
}

// order 2 exchanges the row and channel axes but preserves contiguous rows.
static __global__ void permute_row_vectors_kernel(const uint4* src, uint4* dst, int w, int h, int c,
                                          size_t in_cstep, size_t out_cstep, int count)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (unsigned)count)
        return;

    const int row = i / w;
    const int x = i % w;
    const int channel = row % c;
    const int y = row / c;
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
    const int count = w * input.h * input.c;
    permute_row_vectors_kernel<<<1 + (count - 1) / 256, 256, 0, stream>>>(static_cast<const uint4*>(input.gpu_data),
        static_cast<uint4*>(output.gpu_data), w, input.h, input.c, input.cstep / lanes, output.cstep / lanes, count);
    return check_permute_launch();
}

// Strides are measured in 16-bit words for either storage format.
static __global__ void permute_words_kernel(const unsigned short* src, unsigned short* dst,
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

int permute_cuda_16bit(const CudaMat& input, CudaMat& output, const int* axes, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Permute forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (input.dims == 3 && axes[1] == 2 && axes[0] == 0 && vector_rows_aligned(input, output))
        return permute_contiguous_rows(input, output, stream);

    if (input.dims <= 3 && axes[0] != 0 && input.w >= 8 && output.w >= 8)
    {
        return launch_permute_transpose<unsigned short>(input, output, axes[0], axes[1], stream);
    }

    const size_t strides[] = {1u, (size_t)input.w, input.dims == 3 ? input.cstep : (size_t)input.w * input.h, input.cstep};
    const size_t sz = input.dims == 4 ? strides[axes[2]] : 0;
    const size_t sc = input.dims >= 3 ? strides[axes[input.dims - 1]] : 0;
    const int count = output.w * output.h * output.d * output.c;
    permute_words_kernel<<<1 + (count - 1) / 256, 256, 0, stream>>>(static_cast<const unsigned short*>(input.gpu_data),
        static_cast<unsigned short*>(output.gpu_data), output.w, output.h, output.d, count, output.cstep,
        strides[axes[0]], strides[axes[1]], sz, sc);
    return check_permute_launch();
}

int permute_cuda(const CudaMat& input_blob, CudaMat& output_blob, int order_type, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Permute forward failed  get_stream returned %d", ret);
        return ret;
    }

    const int dims = input_blob.dims;

    if (dims == 2)
    {
        if (input_blob.w == 1 || input_blob.h == 1)
        {
            const size_t bytes = (size_t)input_blob.w * input_blob.h * input_blob.elemsize;
            const cudaError_t err = cudaMemcpyAsync(output_blob.gpu_data, input_blob.gpu_data, bytes, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess)
                NCNN_LOGE("  *  CUDA Permute forward failed  cudaMemcpyAsync failed  %s", cudaGetErrorString(err));
            return err == cudaSuccess ? 0 : -1;
        }
        return launch_permute_transpose<unsigned>(input_blob, output_blob, 1, 0, stream);
    }

    if (dims == 3)
    {
        if (order_type == 2 && vector_rows_aligned(input_blob, output_blob))
            return permute_contiguous_rows(input_blob, output_blob, stream);

        if (order_type == 1)
            return launch_permute_transpose<unsigned>(input_blob, output_blob, 1, 0, stream);

        if (order_type == 3 && input_blob.w >= 16 && input_blob.c >= 16)
            return launch_permute_transpose<unsigned>(input_blob, output_blob, 2, 0, stream);

        if (order_type == 4)
        {
            const dim3 block(32, 8);
            const dim3 grid((input_blob.h + block.x - 1) / block.x,
                            (input_blob.c + block.y - 1) / block.y,
                            (input_blob.w + 7) / 8);

            permute_3d_hcw_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(input_blob.gpu_data),
                static_cast<float*>(output_blob.gpu_data),
                input_blob.w,
                input_blob.h,
                input_blob.c,
                input_blob.cstep,
                output_blob.cstep);

            return check_permute_launch();
        }

        if (order_type == 5 && input_blob.c % 4 == 0 && input_blob.w >= 8 && input_blob.w % 4 == 0)
        {
            const dim3 block(8, 32);
            const dim3 grid(((input_blob.c / 4) + block.x - 1) / block.x,
                            (input_blob.h + block.y - 1) / block.y,
                            (input_blob.w + 7) / 8);

            permute_3d_chw_vec4_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(input_blob.gpu_data),
                static_cast<float*>(output_blob.gpu_data),
                input_blob.w,
                input_blob.h,
                input_blob.c,
                input_blob.cstep,
                output_blob.cstep);

            return check_permute_launch();
        }

        if (order_type == 5 && input_blob.w <= 128)
        {
            const dim3 block(32, 8);
            const dim3 grid((input_blob.c + block.x - 1) / block.x,
                            (input_blob.h + block.y - 1) / block.y,
                            (input_blob.w + 7) / 8);

            permute_3d_chw_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(input_blob.gpu_data),
                static_cast<float*>(output_blob.gpu_data),
                input_blob.w,
                input_blob.h,
                input_blob.c,
                input_blob.cstep,
                output_blob.cstep);

            return check_permute_launch();
        }

        switch (order_type)
        {
        case 2: return launch_permute_direct<3, 2>(input_blob, output_blob, stream);
        case 3: return launch_permute_direct<3, 3>(input_blob, output_blob, stream);
        case 5: return launch_permute_direct<3, 5>(input_blob, output_blob, stream);
        default: return -1;
        }
    }

    if (dims == 4)
    {
        if (order_type == 4)
        {
            const dim3 block(32, 8);
            const dim3 grid((input_blob.h + block.x - 1) / block.x,
                            (input_blob.d + block.y - 1) / block.y,
                            input_blob.c * ((input_blob.w + 7) / 8));

            permute_4d_hdwc_kernel<<<grid, block, 0, stream>>>(
                static_cast<const float*>(input_blob.gpu_data),
                static_cast<float*>(output_blob.gpu_data),
                input_blob.w,
                input_blob.h,
                input_blob.d,
                input_blob.c,
                input_blob.cstep,
                output_blob.cstep);

            return check_permute_launch();
        }

        switch (order_type)
        {
        case 1: return launch_permute_direct<4, 1>(input_blob, output_blob, stream);
        case 2: return launch_permute_direct<4, 2>(input_blob, output_blob, stream);
        case 3: return launch_permute_direct<4, 3>(input_blob, output_blob, stream);
        case 5: return launch_permute_direct<4, 5>(input_blob, output_blob, stream);
        case 6: return launch_permute_direct<4, 6>(input_blob, output_blob, stream);
        case 7: return launch_permute_direct<4, 7>(input_blob, output_blob, stream);
        case 8: return launch_permute_direct<4, 8>(input_blob, output_blob, stream);
        case 9: return launch_permute_direct<4, 9>(input_blob, output_blob, stream);
        case 10: return launch_permute_direct<4, 10>(input_blob, output_blob, stream);
        case 11: return launch_permute_direct<4, 11>(input_blob, output_blob, stream);
        case 12: return launch_permute_direct<4, 12>(input_blob, output_blob, stream);
        case 13: return launch_permute_direct<4, 13>(input_blob, output_blob, stream);
        case 14: return launch_permute_direct<4, 14>(input_blob, output_blob, stream);
        case 15: return launch_permute_direct<4, 15>(input_blob, output_blob, stream);
        case 16: return launch_permute_direct<4, 16>(input_blob, output_blob, stream);
        case 17: return launch_permute_direct<4, 17>(input_blob, output_blob, stream);
        case 18: return launch_permute_direct<4, 18>(input_blob, output_blob, stream);
        case 19: return launch_permute_direct<4, 19>(input_blob, output_blob, stream);
        case 20: return launch_permute_direct<4, 20>(input_blob, output_blob, stream);
        case 21: return launch_permute_direct<4, 21>(input_blob, output_blob, stream);
        case 22: return launch_permute_direct<4, 22>(input_blob, output_blob, stream);
        case 23: return launch_permute_direct<4, 23>(input_blob, output_blob, stream);
        default: return -1;
        }
    }

    return -1;
}

} // namespace ncnn

#endif // NCNN_CUDA
