// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flip_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __global__ void flip_kernel(const T* src, T* dst, int w, int h, int d, int c, int in_step, int out_step, int mask)
    {
        const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
        const int plane = w * h * d;
        if (i >= plane * c)
            return;

        const int q = i / plane;
        const int pos = i - q * plane;
        const int z = pos / (w * h);
        const int y = pos / w - z * h;
        const int x = pos % w;
        const int sx = mask & 1 ? w - 1 - x : x;
        const int sy = mask & 2 ? h - 1 - y : y;
        const int sz = mask & 4 ? d - 1 - z : z;
        const int sq = mask & 8 ? c - 1 - q : q;
        dst[q * out_step + pos] = src[sq * in_step + (sz * h + sy) * w + sx];
    }

    template<int bytes>
    static __device__ __forceinline__ unsigned int flip_word(unsigned int value)
    {
        if constexpr (bytes == 1)
            return __byte_perm(value, 0, 0x0123);
        if constexpr (bytes == 2)
            return __byte_perm(value, 0, 0x1032);
        return value;
    }

    // The x dimension is expressed in packets on aligned rows. Reverse both
    // the packet order and the lanes in each packet for a horizontal flip.
    template<typename V, int bytes>
    static __global__ void flip_rows_kernel(const V* src, V* dst, int w, int h, int d, int c, size_t in_step, size_t out_step, int mask)
    {
        const unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
        const unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
        if (x >= w || y >= h)
            return;
        const unsigned int q = d == 1 ? blockIdx.z : blockIdx.z / d;
        const unsigned int z = blockIdx.z - q * d;
        const unsigned int sq = mask & 8 ? c - 1 - q : q;
        const unsigned int sz = mask & 4 ? d - 1 - z : z;
        const unsigned int sy = mask & 2 ? h - 1 - y : y;
        const unsigned int sx = mask & 1 ? w - 1 - x : x;
        V v = src[sq * in_step + (sz * h + sy) * w + sx];
        if constexpr (std::is_same<V, uint4>::value)
        {
            if (mask & 1)
                v = make_uint4(flip_word<bytes>(v.w), flip_word<bytes>(v.z), flip_word<bytes>(v.y), flip_word<bytes>(v.x));
        }
        dst[q * out_step + (z * h + y) * w + x] = v;
    }

    template<typename V, int bytes>
    static void flip_rows(const CudaMat& input_blob, CudaMat& output_blob, int mask, cudaStream_t stream)
    {
        constexpr int lanes = sizeof(V) / bytes;
        const unsigned int w = input_blob.w / lanes;
        const unsigned int tile = w <= 32 ? 32 : w <= 64 ? 64 : 128;
        const dim3 threads_per_block(tile, 128 / tile);
        const dim3 blocks_per_grid((w + tile - 1) / tile, (input_blob.h + threads_per_block.y - 1) / threads_per_block.y,
                                   input_blob.d * input_blob.c);
        flip_rows_kernel<V, bytes><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            (const V*)input_blob.gpu_data, (V*)output_blob.gpu_data, w, input_blob.h, input_blob.d, input_blob.c,
            input_blob.cstep / lanes, output_blob.cstep / lanes, mask);
    }

    template<typename T>
    static void flip_launch(const CudaMat& input_blob, CudaMat& output_blob, int mask, cudaStream_t stream)
    {
        if (input_blob.w >= 32 && input_blob.h <= 65535 && (size_t)input_blob.d * input_blob.c <= 65535)
        {
            if (input_blob.refcount && output_blob.refcount && input_blob.w % (16 / sizeof(T)) == 0)
                flip_rows<uint4, sizeof(T)>(input_blob, output_blob, mask, stream);
            else
                flip_rows<T, sizeof(T)>(input_blob, output_blob, mask, stream);
            return;
        }

        const unsigned int count = input_blob.w * input_blob.h * input_blob.d * input_blob.c;
        const unsigned int threads_per_block = 256;
        const unsigned int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
        flip_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            (const T*)input_blob.gpu_data, (T*)output_blob.gpu_data, input_blob.w, input_blob.h, input_blob.d, input_blob.c,
            (int)input_blob.cstep, (int)output_blob.cstep, mask);
    }

    int flip_cuda(const CudaMat& input_blob, CudaMat& output_blob, int mask, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Flip forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 4u)
            flip_launch<unsigned int>(input_blob, output_blob, mask, stream);
        else if (input_blob.elemsize == 2u)
            flip_launch<unsigned short>(input_blob, output_blob, mask, stream);
        else
            flip_launch<unsigned char>(input_blob, output_blob, mask, stream);

        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Flip forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
