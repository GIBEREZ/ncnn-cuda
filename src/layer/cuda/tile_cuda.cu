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

// With one repeated axis and no channel gaps, Tile repeats contiguous
// spans of the input. A thread handles one input vector and the second
// grid dimension distributes copies over multiple blocks.
template<typename T>
__global__ void tile_repeat_kernel(const T* __restrict__ input_blob, T* __restrict__ output_blob,
                                   unsigned count, unsigned span, unsigned repeats)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const T value = input_blob[i];
    const unsigned group = count == span ? 0 : i / span;
    const unsigned first = i + group * (repeats - 1) * span;
    for (unsigned copy = blockIdx.y; copy < repeats; copy += gridDim.y)
        output_blob[first + copy * span] = value;
}

template<typename T>
int tile_repeat_contiguous(const CudaMat& input_blob, CudaMat& output_blob, size_t count_bytes, size_t span_bytes, unsigned repeats, cudaStream_t stream)
{
    // CudaMat bounds the total element count by INT_MAX.
    const unsigned count = (unsigned)(count_bytes / sizeof(T));
    const unsigned span = (unsigned)(span_bytes / sizeof(T));
    const unsigned threads_per_block = 128;
    const unsigned blocks_x = (count + threads_per_block - 1) / threads_per_block;
    // Parallelize all copies of small inputs. Once the input itself supplies
    // enough blocks, reuse each load for up to four stores in the usual case.
    const unsigned splits = blocks_x < 128 ? repeats : (repeats + 3) / 4;
    const dim3 blocks_per_grid(blocks_x, splits > 65535 ? 65535 : splits);
    tile_repeat_kernel<T><<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const T*>(input_blob.gpu_data),
                                                                 static_cast<T*>(output_blob.gpu_data), count, span, repeats);
    return tile_check_launch();
}

template<typename T>
__global__ void tile_copy_kernel(const T* __restrict__ input_blob,
                                      T* __restrict__ output_blob,
                                      int in_w,
                                      int in_h,
                                      int in_d,
                                      int in_c,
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
    const unsigned row = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out_w || row >= (unsigned)(out_h * out_d))
        return;

    const int q = blockIdx.z;
    const int oz = out_d == 1 ? 0 : row / out_h;
    const int oy = out_d == 1 ? row : row - oz * out_h;

    const int ix = repeat_w == 1 ? x : x % in_w;
    const int iy = repeat_h == 1 ? oy : oy % in_h;
    const int iz = repeat_d == 1 ? oz : oz % in_d;

    const int iq = q < in_c ? q : q % in_c;
    const size_t src_index = (size_t)iq * in_cstep + (size_t)iz * in_h * in_w + (size_t)iy * in_w + ix;
    const size_t dst_index = (size_t)q * out_cstep + (size_t)oz * out_h * out_w + (size_t)oy * out_w + x;
    output_blob[dst_index] = input_blob[src_index];
}

template<typename T>
__global__ void tile_copy_flat_kernel(const T* __restrict__ input_blob,
                                           T* __restrict__ output_blob,
                                           int in_w,
                                           int in_h,
                                           int in_d,
                                           int in_c,
                                           size_t in_cstep,
                                           int out_w,
                                           int out_h,
                                           int out_d,
                                           size_t out_cstep,
                                           int repeat_w,
                                           int repeat_h,
                                           int repeat_d,
                                           unsigned total)
{
    const unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    unsigned remainder = index;
    const int x = (int)(remainder % out_w);
    remainder /= out_w;
    const int y = (int)(remainder % out_h);
    remainder /= out_h;
    const int oz = (int)(remainder % out_d);
    const int q = (int)(remainder / out_d);

    const int ix = repeat_w == 1 ? x : x % in_w;
    const int iy = repeat_h == 1 ? y : y % in_h;
    const int iz = repeat_d == 1 ? oz : oz % in_d;

    const int iq = q < in_c ? q : q % in_c;
    const size_t src_index = (size_t)iq * in_cstep + (size_t)iz * in_h * in_w + (size_t)iy * in_w + ix;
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
int tile_cuda_launch(const CudaMat& input_blob, CudaMat& output_blob, int repeat_w, int repeat_h, int repeat_d, cudaStream_t stream)
{
    const int vector_width = (int)(sizeof(T) / input_blob.elemsize);
    const int in_w = input_blob.w / vector_width;
    const int out_w = output_blob.w / vector_width;
    const size_t in_cstep = input_blob.cstep / vector_width;
    const size_t out_cstep = output_blob.cstep / vector_width;

    // Assign a warp or less per short row and cover several rows in a block.
    const unsigned width = out_w <= 8 ? 8 : out_w <= 16 ? 16 : out_w <= 32 ? 32 : out_w <= 64 ? 64 : 128;
    const unsigned height = 128 / width;
    const unsigned blocks_x = (out_w - 1) / width + 1;
    const int rows = output_blob.d * output_blob.h;

    const T* src = static_cast<const T*>(input_blob.gpu_data);
    T* dst = static_cast<T*>(output_blob.gpu_data);

    // clang-format off
    const unsigned blocks_y = (rows - 1) / height + 1;
    if (blocks_y <= 65535 && output_blob.c <= 65535)
    {
        const dim3 threads_per_block(width, height);
        const dim3 blocks_per_grid(blocks_x, blocks_y, output_blob.c);
        tile_copy_kernel<T><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst,
                                                  in_w, input_blob.h, input_blob.d, input_blob.c, in_cstep,
                                                  out_w, output_blob.h, output_blob.d, out_cstep,
                                                  repeat_w, repeat_h, repeat_d);
    }
    else
    {
        const int threads_per_block = 256;
        const unsigned total = (unsigned)out_w * rows * output_blob.c;
        const int blocks_per_grid = (int)((total + threads_per_block - 1) / threads_per_block);
        tile_copy_flat_kernel<T><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst,
                                                           in_w, input_blob.h, input_blob.d, input_blob.c, in_cstep,
                                                           out_w, output_blob.h, output_blob.d, out_cstep,
                                                           repeat_w, repeat_h, repeat_d, total);
    }
    // clang-format on

    return tile_check_launch();
}

} // namespace

int tile_cuda(const CudaMat& input_blob, CudaMat& output_blob, int repeat_w, int repeat_h, int repeat_d, int repeat_c, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Tile forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (input_blob.gpu_data == 0 || output_blob.gpu_data == 0)
    {
        NCNN_LOGE("  *  CUDA Tile forward failed  input or output storage is missing");
        return -1;
    }

    const size_t plane = (size_t)input_blob.w * input_blob.h * input_blob.d;
    const size_t out_plane = (size_t)output_blob.w * output_blob.h * output_blob.d;
    const int axes = (repeat_w > 1) + (repeat_h > 1) + (repeat_d > 1) + (repeat_c > 1);
    if (axes <= 1 && (input_blob.c == 1 || input_blob.cstep == plane)
        && (output_blob.c == 1 || output_blob.cstep == out_plane))
    {
        const size_t count = plane * input_blob.c;
        size_t span = count;
        if (repeat_w > 1)
            span = input_blob.w;
        else if (repeat_h > 1)
            span = (size_t)input_blob.w * input_blob.h;
        else if (repeat_d > 1)
            span = plane;
        const unsigned repeats = repeat_w * repeat_h * repeat_d * repeat_c;
        const size_t count_bytes = count * input_blob.elemsize;
        const size_t span_bytes = span * input_blob.elemsize;

        // A promoted matrix can be a subview. Both addresses and every
        // repeated span must allow the chosen vector load and store.
        const uintptr_t alignment = (uintptr_t)input_blob.gpu_data | (uintptr_t)output_blob.gpu_data | span_bytes;
        if ((alignment & 15) == 0)
            return tile_repeat_contiguous<uint4>(input_blob, output_blob, count_bytes, span_bytes, repeats, stream);
        if ((alignment & 7) == 0)
            return tile_repeat_contiguous<uint2>(input_blob, output_blob, count_bytes, span_bytes, repeats, stream);
        if ((alignment & 3) == 0)
            return tile_repeat_contiguous<unsigned>(input_blob, output_blob, count_bytes, span_bytes, repeats, stream);
        if ((alignment & 1) == 0)
            return tile_repeat_contiguous<unsigned short>(input_blob, output_blob, count_bytes, span_bytes, repeats, stream);
        return tile_repeat_contiguous<unsigned char>(input_blob, output_blob, count_bytes, span_bytes, repeats, stream);
    }

    // Mixed axes and pitched channels gather each valid output directly.
    // No channel padding is read or written, including for offset views.
    const bool vectorized = tile_cuda_use_vector(input_blob, output_blob);
    if (input_blob.elemsize == 1u)
    {
        if (vectorized)
            return tile_cuda_launch<uchar4>(input_blob, output_blob, repeat_w, repeat_h, repeat_d, stream);
        return tile_cuda_launch<unsigned char>(input_blob, output_blob, repeat_w, repeat_h, repeat_d, stream);
    }
    if (input_blob.elemsize == 2u)
    {
        if (vectorized)
            return tile_cuda_launch<ushort4>(input_blob, output_blob, repeat_w, repeat_h, repeat_d, stream);
        return tile_cuda_launch<unsigned short>(input_blob, output_blob, repeat_w, repeat_h, repeat_d, stream);
    }
    if (vectorized)
        return tile_cuda_launch<float4>(input_blob, output_blob, repeat_w, repeat_h, repeat_d, stream);
    return tile_cuda_launch<float>(input_blob, output_blob, repeat_w, repeat_h, repeat_d, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
