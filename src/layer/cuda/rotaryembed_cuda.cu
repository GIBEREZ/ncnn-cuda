// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rotaryembed_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

static __global__ void rotaryembed_half_vec4_kernel(const float* __restrict__ input, const float* __restrict__ cos_cache,
                                                    const float* __restrict__ sin_cache, float* __restrict__ output,
                                                    int embed_dim, int seqlen, int num_heads, int cstep,
                                                    int cache_w, bool separate_halves)
{
    const int half = embed_dim >> 1;
    const int pair_vectors = half >> 2;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int vector = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= seqlen * num_heads || vector >= pair_vectors)
        return;

    const int head = row / seqlen;
    const int position = row - head * seqlen;
    const int offset = head * cstep + position * embed_dim + vector * 4;
    const int cache_offset = position * cache_w + vector * 4;
    const int cache_offset1 = separate_halves ? cache_offset + half : cache_offset;

    const float4 x0 = *reinterpret_cast<const float4*>(input + offset);
    const float4 x1 = *reinterpret_cast<const float4*>(input + offset + half);
    const float4 c0 = *reinterpret_cast<const float4*>(cos_cache + cache_offset);
    const float4 s0 = *reinterpret_cast<const float4*>(sin_cache + cache_offset);
    const float4 c1 = *reinterpret_cast<const float4*>(cos_cache + cache_offset1);
    const float4 s1 = *reinterpret_cast<const float4*>(sin_cache + cache_offset1);

    const float4 y0 = make_float4(x0.x * c0.x - x1.x * s0.x,
                                  x0.y * c0.y - x1.y * s0.y,
                                  x0.z * c0.z - x1.z * s0.z,
                                  x0.w * c0.w - x1.w * s0.w);
    const float4 y1 = make_float4(x0.x * s1.x + x1.x * c1.x,
                                  x0.y * s1.y + x1.y * c1.y,
                                  x0.z * s1.z + x1.z * c1.z,
                                  x0.w * s1.w + x1.w * c1.w);

    *reinterpret_cast<float4*>(output + offset) = y0;
    *reinterpret_cast<float4*>(output + offset + half) = y1;
}

static __global__ void rotaryembed_half_kernel(const float* __restrict__ input, const float* __restrict__ cos_cache,
                                               const float* __restrict__ sin_cache, float* __restrict__ output,
                                               int embed_dim, int seqlen, int num_heads, int cstep,
                                               int cache_w, bool separate_halves)
{
    const int half = embed_dim >> 1;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= seqlen * num_heads || pair >= half)
        return;

    const int head = row / seqlen;
    const int position = row - head * seqlen;
    const int offset = head * cstep + position * embed_dim + pair;
    const int cache_offset = position * cache_w + pair;
    const int cache_offset1 = separate_halves ? cache_offset + half : cache_offset;

    const float x0 = input[offset];
    const float x1 = input[offset + half];
    output[offset] = x0 * cos_cache[cache_offset] - x1 * sin_cache[cache_offset];
    output[offset + half] = x0 * sin_cache[cache_offset1] + x1 * cos_cache[cache_offset1];
}

static __global__ void rotaryembed_interleaved_kernel(const float* __restrict__ input, const float* __restrict__ cos_cache,
                                                      const float* __restrict__ sin_cache, float* __restrict__ output,
                                                      int embed_dim, int seqlen, int num_heads, int cstep, int cache_w)
{
    const int half = embed_dim >> 1;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int pair = blockIdx.y * blockDim.x + threadIdx.x;
    if (row >= seqlen * num_heads || pair >= half)
        return;

    const int head = row / seqlen;
    const int position = row - head * seqlen;
    const int offset = head * cstep + position * embed_dim + pair * 2;
    const int cache_offset = position * cache_w + pair;

    const float x0 = input[offset];
    const float x1 = input[offset + 1];
    const float cos_value = cos_cache[cache_offset];
    const float sin_value = sin_cache[cache_offset];
    output[offset] = x0 * cos_value - x1 * sin_value;
    output[offset + 1] = x0 * sin_value + x1 * cos_value;
}

static dim3 rotaryembed_block(int work)
{
    int block_x = work < 32 ? work : 32;
    if (block_x < 1)
        block_x = 1;
    int block_y = 256 / block_x;
    if (block_y > 32)
        block_y = 32;
    if (block_y < 1)
        block_y = 1;
    return dim3(block_x, block_y);
}

template<bool bf16>
static __device__ float rotary_load(const void* data, size_t offset, bool narrow)
{
    if (!narrow)
        return static_cast<const float*>(data)[offset];
    unsigned short bits = static_cast<const unsigned short*>(data)[offset];
    return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
}

template<bool bf16>
static __device__ void rotary_store(void* data, size_t offset, bool narrow, float value)
{
    if (narrow)
    {
        // Match ncnn::float32_to_bfloat16, including ties away from zero.
        static_cast<unsigned short*>(data)[offset] = bf16 ? (__float_as_uint(value) + 0x8000u) >> 16
                                                         : __half_as_ushort(__float2half_rn(value));
    }
    else
        static_cast<float*>(data)[offset] = value;
}

template<bool bf16, bool half_arithmetic>
static __global__ void rotaryembed_storage_kernel(const void* input, const void* cosine, const void* sine, void* output,
                                                   int width, int height, int heads, size_t cstep, int cos_w, int sin_w,
                                                   bool narrow, bool narrow_cos, bool narrow_sin, bool interleaved)
{
    int half_width = width / 2;
    int pair = blockIdx.y * blockDim.x + threadIdx.x;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (pair >= half_width || row >= height * heads)
        return;
    int head = row / height;
    int y = row % height;
    size_t a = head * cstep + (size_t)y * width + (interleaved ? 2 * pair : pair);
    size_t b = a + (interleaved ? 1 : half_width);
    size_t cos_index = (size_t)y * cos_w + pair;
    size_t sin_index = (size_t)y * sin_w + pair;
    int second = !interleaved && cos_w == width ? half_width : 0;
    float x0 = rotary_load<bf16>(input, a, narrow);
    float x1 = rotary_load<bf16>(input, b, narrow);
    float c0 = rotary_load<bf16>(cosine, cos_index, narrow_cos);
    float s0 = rotary_load<bf16>(sine, sin_index, narrow_sin);
    float c1 = rotary_load<bf16>(cosine, cos_index + second, narrow_cos);
    float s1 = rotary_load<bf16>(sine, sin_index + second, narrow_sin);
    float y0, y1;
    if (half_arithmetic)
    {
        y0 = __half2float(__hsub(__hmul_rn(__float2half(x0), __float2half(c0)), __hmul_rn(__float2half(x1), __float2half(s0))));
        y1 = __half2float(__hadd(__hmul_rn(__float2half(x0), __float2half(s1)), __hmul_rn(__float2half(x1), __float2half(c1))));
    }
    else
    {
        y0 = __fmul_rn(x0, c0) - __fmul_rn(x1, s0);
        y1 = __fmul_rn(x0, s1) + __fmul_rn(x1, c1);
    }
    rotary_store<bf16>(output, a, narrow, y0);
    rotary_store<bf16>(output, b, narrow, y1);
}

int rotaryembed_cuda(const CudaMat& bottom_blob, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& top_blob, int interleaved, const Option& opt)
{
    const int embed_dim = bottom_blob.w;
    const int seqlen = bottom_blob.h;
    const int num_heads = bottom_blob.c;
    if (embed_dim <= 0 || seqlen <= 0 || num_heads <= 0 || (embed_dim & 1)
        || (bottom_blob.dims == 4 && bottom_blob.d != 1))
        return -1;

    const int half = embed_dim >> 1;
    const int sin_columns = !interleaved && cos_cache.w == embed_dim ? embed_dim : half;
    if (cos_cache.w < half || sin_cache.w < sin_columns)
        return -1;
    if (cos_cache.h < seqlen || sin_cache.h < seqlen)
        return -1;
    if ((size_t)bottom_blob.cstep * num_heads > 0x7fffffff)
        return -1;

    const int rows = seqlen * num_heads;
    const float* input = static_cast<const float*>(bottom_blob.gpu_data);
    const float* cos_ptr = static_cast<const float*>(cos_cache.gpu_data);
    const float* sin_ptr = static_cast<const float*>(sin_cache.gpu_data);
    float* output = static_cast<float*>(top_blob.gpu_data);
    const int cache_w = cos_cache.w;

    if (bottom_blob.elemsize == 2u || cos_cache.elemsize == 2u || sin_cache.elemsize == 2u || sin_cache.w != cache_w)
    {
        const dim3 block = rotaryembed_block(half);
        const dim3 grid((rows + block.y - 1) / block.y, (half + block.x - 1) / block.x);
        auto kernel = opt.use_bf16_storage ? rotaryembed_storage_kernel<true, false>
                    : opt.use_fp16_arithmetic && bottom_blob.elemsize == 2u ? rotaryembed_storage_kernel<false, true>
                                                                           : rotaryembed_storage_kernel<false, false>;
        kernel<<<grid, block>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, bottom_blob.cstep, cache_w, sin_cache.w,
                                bottom_blob.elemsize == 2u, cos_cache.elemsize == 2u, sin_cache.elemsize == 2u, interleaved != 0);
    }
    else if (interleaved)
    {
        const dim3 block = rotaryembed_block(half);
        const dim3 grid((rows + block.y - 1) / block.y, (half + block.x - 1) / block.x);
        rotaryembed_interleaved_kernel<<<grid, block>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, (int)bottom_blob.cstep, cache_w);
    }
    else if (half % 4 == 0 && cache_w % 4 == 0)
    {
        const int pair_vectors = half / 4;
        const dim3 block = rotaryembed_block(pair_vectors);
        const dim3 grid((rows + block.y - 1) / block.y, (pair_vectors + block.x - 1) / block.x);
        const bool separate_halves = cache_w == embed_dim;
        rotaryembed_half_vec4_kernel<<<grid, block>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, (int)bottom_blob.cstep, cache_w, separate_halves);
    }
    else
    {
        const dim3 block = rotaryembed_block(half);
        const dim3 grid((rows + block.y - 1) / block.y, (half + block.x - 1) / block.x);
        const bool separate_halves = cache_w == embed_dim;
        rotaryembed_half_kernel<<<grid, block>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, (int)bottom_blob.cstep, cache_w, separate_halves);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("CUDA RotaryEmbed forward failed: %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
