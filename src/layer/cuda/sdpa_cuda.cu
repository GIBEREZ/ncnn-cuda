// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa_cuda.h"

#if NCNN_CUDA

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace ncnn {

static int sdpa_cuda_check_error();

struct SDPACudaParam
{
    int src_seqlen;
    int dst_seqlen;
    int embed_dim;
    int out_embed_dim;
    int out_start;
    int out_count;
    int num_heads;
    int num_heads_per_group;
    int attn_mask_dims;
    int attn_mask_channels;
    int mask_w;
    int queries_per_block;
    size_t query_cstep;
    size_t key_cstep;
    size_t value_cstep;
    size_t output_cstep;
    size_t mask_cstep;
    float scale;
};

__device__ __forceinline__ float sdpa_cuda_warp_sum(float value)
{
    value += __shfl_down_sync(0xffffffffu, value, 16);
    value += __shfl_down_sync(0xffffffffu, value, 8);
    value += __shfl_down_sync(0xffffffffu, value, 4);
    value += __shfl_down_sync(0xffffffffu, value, 2);
    value += __shfl_down_sync(0xffffffffu, value, 1);
    return value;
}

__device__ __forceinline__ float sdpa_cuda_warp_max(float value)
{
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, 16));
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, 8));
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, 4));
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, 2));
    value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, 1));
    return value;
}

__global__ void sdpa_attention_kernel(const float* __restrict__ query,
                                           const float* __restrict__ key,
                                           const float* __restrict__ value,
                                           const float* __restrict__ attn_mask,
                                           float* __restrict__ output,
                                           SDPACudaParam p)
{
    const int lane = threadIdx.x & 31;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int row_count = p.src_seqlen * p.num_heads;
    if (warp >= row_count)
        return;

    const int head = warp / p.src_seqlen;
    const int row = warp - head * p.src_seqlen;
    const int kv_head = head / p.num_heads_per_group;

    const float* qptr = query + (size_t)head * p.query_cstep + (size_t)row * p.embed_dim;
    const float* kptr_base = key + (size_t)kv_head * p.key_cstep;
    const float* vptr_base = value + (size_t)kv_head * p.value_cstep;
    const float* maskptr = attn_mask;
    if (attn_mask && p.attn_mask_channels > 1)
        maskptr += (size_t)head * p.mask_cstep;
    if (maskptr)
        maskptr += (size_t)row * p.mask_w;

    float query_value[8];
    const bool cache_query = p.embed_dim <= 256;
    if (cache_query)
    {
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const int d = lane + i * 32;
            query_value[i] = d < p.embed_dim ? qptr[d] : 0.f;
        }
    }

    float output_value[8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
        output_value[i] = 0.f;

    float row_max = -FLT_MAX;
    float row_sum = 0.f;
    for (int j = 0; j < p.dst_seqlen; j++)
    {
        const float* kptr = kptr_base + (size_t)j * p.embed_dim;
        float dot = 0.f;

        if (cache_query)
        {
            #pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const int d = lane + i * 32;
                if (d < p.embed_dim)
                    dot = fmaf(query_value[i], kptr[d], dot);
            }
        }
        else
        {
            for (int d = lane; d < p.embed_dim; d += 32)
                dot = fmaf(qptr[d], kptr[d], dot);
        }

        dot = sdpa_cuda_warp_sum(dot);

        float probability = 0.f;
        float correction = 0.f;
        if (lane == 0)
        {
            float score = dot * p.scale;
            if (maskptr)
                score += maskptr[j];

            const float new_max = score > row_max ? score : row_max;
            // A finite mask may leave the maximum at -FLT_MAX. The initial sums are already zero.
            correction = __expf(row_max - new_max);
            probability = __expf(score - new_max);
            row_sum = row_sum * correction + probability;
            row_max = new_max;
        }
        probability = __shfl_sync(0xffffffffu, probability, 0);
        correction = __shfl_sync(0xffffffffu, correction, 0);

        const float* vptr = vptr_base + (size_t)j * p.out_embed_dim;
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const int o = p.out_start + lane + i * 32;
            if (o < p.out_start + p.out_count)
                output_value[i] = fmaf(probability, vptr[o], output_value[i] * correction);
        }
    }

    row_sum = __shfl_sync(0xffffffffu, row_sum, 0);
    const float inv_sum = 1.f / row_sum;
    float* outptr = output + (size_t)head * p.output_cstep + (size_t)row * p.out_embed_dim + p.out_start;
    #pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const int o = lane + i * 32;
        if (o < p.out_count)
            outptr[o] = output_value[i] * inv_sum;
    }
}

__global__ void sdpa_tiled_attention_kernel(const float* __restrict__ query,
                                                 const float* __restrict__ key,
                                                 const float* __restrict__ value,
                                                 const float* __restrict__ attn_mask,
                                                 float* __restrict__ output,
                                                 SDPACudaParam p)
{
    constexpr int keys_per_tile = 32;
    extern __shared__ float shared[];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int max_dim = p.embed_dim > p.out_embed_dim ? p.embed_dim : p.out_embed_dim;
    float* tile = shared;
    float* probabilities = tile + keys_per_tile * (max_dim + 1);
    const int query_tiles = (p.src_seqlen + p.queries_per_block - 1) / p.queries_per_block;
    const int head = blockIdx.x / query_tiles;
    const int query_tile = blockIdx.x - head * query_tiles;
    const int row = query_tile * p.queries_per_block + warp;
    const bool active = row < p.src_seqlen;
    const int kv_head = head / p.num_heads_per_group;

    const float* qptr = query + (size_t)head * p.query_cstep + (size_t)row * p.embed_dim;
    const float* kptr_base = key + (size_t)kv_head * p.key_cstep;
    const float* vptr_base = value + (size_t)kv_head * p.value_cstep;
    const float* maskptr = attn_mask;
    if (maskptr && p.attn_mask_channels > 1)
        maskptr += (size_t)head * p.mask_cstep;
    if (maskptr)
        maskptr += (size_t)row * p.mask_w;

    float output_value[8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
    {
        output_value[i] = 0.f;
    }

    float row_max = -FLT_MAX;
    float row_sum = 0.f;
    for (int key_start = 0; key_start < p.dst_seqlen; key_start += keys_per_tile)
    {
        const int key_count = min(keys_per_tile, p.dst_seqlen - key_start);
        const int load_count = key_count * p.embed_dim;
        for (int index = threadIdx.x; index < load_count; index += blockDim.x)
        {
            const int j = index / p.embed_dim;
            const int d = index - j * p.embed_dim;
            tile[j * (p.embed_dim + 1) + d] = kptr_base[(size_t)(key_start + j) * p.embed_dim + d];
        }
        __syncthreads();

        float score = -FLT_MAX;
        if (active && lane < key_count)
        {
            float dot = 0.f;
            for (int d = 0; d < p.embed_dim; d++)
                dot = fmaf(qptr[d], tile[lane * (p.embed_dim + 1) + d], dot);
            score = dot * p.scale;
            if (maskptr)
                score += maskptr[key_start + lane];
        }

        float tile_max = sdpa_cuda_warp_max(score);
        tile_max = __shfl_sync(0xffffffffu, tile_max, 0);
        const float new_max = fmaxf(row_max, tile_max);
        const float correction = expf(row_max - new_max);
        const float probability = active && lane < key_count ? expf(score - new_max) : 0.f;
        float tile_sum = sdpa_cuda_warp_sum(probability);
        tile_sum = __shfl_sync(0xffffffffu, tile_sum, 0);
        row_sum = row_sum * correction + tile_sum;
        row_max = active ? new_max : row_max;
        if (active)
            probabilities[warp * keys_per_tile + lane] = probability;

        __syncthreads();
        const int value_load_count = key_count * p.out_embed_dim;
        for (int index = threadIdx.x; index < value_load_count; index += blockDim.x)
        {
            const int j = index / p.out_embed_dim;
            const int o = index - j * p.out_embed_dim;
            tile[j * (p.out_embed_dim + 1) + o] = vptr_base[(size_t)(key_start + j) * p.out_embed_dim + o];
        }
        __syncthreads();

        if (active)
        {
            #pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const int o = lane + i * 32;
                if (o < p.out_embed_dim)
                {
                    float acc = output_value[i] * correction;
                    for (int j = 0; j < key_count; j++)
                        acc = fmaf(probabilities[warp * keys_per_tile + j],
                                   tile[j * (p.out_embed_dim + 1) + o], acc);
                    output_value[i] = acc;
                }
            }
        }
        __syncthreads();
    }

    if (active)
    {
        const float inv_sum = 1.f / row_sum;
        float* outptr = output + (size_t)head * p.output_cstep + (size_t)row * p.out_embed_dim;
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const int o = lane + i * 32;
            if (o < p.out_embed_dim)
                outptr[o] = output_value[i] * inv_sum;
        }
    }
}

__global__ void sdpa_tiled16_attention_kernel(const float* __restrict__ query,
                                                   const float* __restrict__ key,
                                                   const float* __restrict__ value,
                                                   const float* __restrict__ attn_mask,
                                                   float* __restrict__ output,
                                                   SDPACudaParam p)
{
    constexpr int queries_per_block = 16;
    constexpr int keys_per_tile = 32;
    extern __shared__ float shared[];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int max_dim = p.embed_dim > p.out_embed_dim ? p.embed_dim : p.out_embed_dim;
    float* tile = shared;
    float* probabilities = tile + keys_per_tile * (max_dim + 1);
    float* query_shared = probabilities + queries_per_block * keys_per_tile;

    const int query_tiles = p.src_seqlen / queries_per_block;
    const int head = blockIdx.x / query_tiles;
    const int query_tile = blockIdx.x - head * query_tiles;
    const int row0 = query_tile * queries_per_block + warp;
    const int row1 = row0 + 8;
    const int kv_head = head / p.num_heads_per_group;

    const int query_row_start = query_tile * queries_per_block;
    for (int index = threadIdx.x; index < queries_per_block * p.embed_dim; index += blockDim.x)
    {
        const int local_row = index / p.embed_dim;
        const int d = index - local_row * p.embed_dim;
        query_shared[local_row * (p.embed_dim + 1) + d]
            = query[(size_t)head * p.query_cstep + (size_t)(query_row_start + local_row) * p.embed_dim + d];
    }
    __syncthreads();

    const float* qptr0 = query_shared + warp * (p.embed_dim + 1);
    const float* qptr1 = query_shared + (warp + 8) * (p.embed_dim + 1);
    const float* kptr_base = key + (size_t)kv_head * p.key_cstep;
    const float* vptr_base = value + (size_t)kv_head * p.value_cstep;
    const float* maskptr0 = attn_mask;
    const float* maskptr1 = attn_mask;
    if (attn_mask && p.attn_mask_channels > 1)
    {
        maskptr0 += (size_t)head * p.mask_cstep;
        maskptr1 += (size_t)head * p.mask_cstep;
    }
    if (maskptr0)
    {
        maskptr0 += (size_t)row0 * p.mask_w;
        maskptr1 += (size_t)row1 * p.mask_w;
    }

    float output_value0[8];
    float output_value1[8];
    #pragma unroll
    for (int i = 0; i < 8; i++)
    {
        output_value0[i] = 0.f;
        output_value1[i] = 0.f;
    }

    float row_max0 = -FLT_MAX;
    float row_sum0 = 0.f;
    float row_max1 = -FLT_MAX;
    float row_sum1 = 0.f;
    for (int key_start = 0; key_start < p.dst_seqlen; key_start += keys_per_tile)
    {
        const int key_count = min(keys_per_tile, p.dst_seqlen - key_start);
        const int load_count = key_count * p.embed_dim;
        for (int index = threadIdx.x; index < load_count; index += blockDim.x)
        {
            const int j = index / p.embed_dim;
            const int d = index - j * p.embed_dim;
            tile[j * (p.embed_dim + 1) + d] = kptr_base[(size_t)(key_start + j) * p.embed_dim + d];
        }
        __syncthreads();

        float score0 = -FLT_MAX;
        float score1 = -FLT_MAX;
        if (lane < key_count)
        {
            float dot0 = 0.f;
            float dot1 = 0.f;
            for (int d = 0; d < p.embed_dim; d++)
            {
                const float kval = tile[lane * (p.embed_dim + 1) + d];
                dot0 = fmaf(qptr0[d], kval, dot0);
                dot1 = fmaf(qptr1[d], kval, dot1);
            }
            score0 = dot0 * p.scale;
            score1 = dot1 * p.scale;
            if (maskptr0)
            {
                score0 += maskptr0[key_start + lane];
                score1 += maskptr1[key_start + lane];
            }
        }

        float tile_max0 = sdpa_cuda_warp_max(score0);
        float tile_max1 = sdpa_cuda_warp_max(score1);
        tile_max0 = __shfl_sync(0xffffffffu, tile_max0, 0);
        tile_max1 = __shfl_sync(0xffffffffu, tile_max1, 0);
        const float new_max0 = fmaxf(row_max0, tile_max0);
        const float new_max1 = fmaxf(row_max1, tile_max1);
        const float correction0 = expf(row_max0 - new_max0);
        const float correction1 = expf(row_max1 - new_max1);
        const float probability0 = lane < key_count ? expf(score0 - new_max0) : 0.f;
        const float probability1 = lane < key_count ? expf(score1 - new_max1) : 0.f;
        float tile_sum0 = sdpa_cuda_warp_sum(probability0);
        float tile_sum1 = sdpa_cuda_warp_sum(probability1);
        tile_sum0 = __shfl_sync(0xffffffffu, tile_sum0, 0);
        tile_sum1 = __shfl_sync(0xffffffffu, tile_sum1, 0);
        row_sum0 = row_sum0 * correction0 + tile_sum0;
        row_sum1 = row_sum1 * correction1 + tile_sum1;
        row_max0 = new_max0;
        row_max1 = new_max1;
        probabilities[warp * 64 + lane] = probability0;
        probabilities[warp * 64 + 32 + lane] = probability1;

        __syncthreads();
        const int value_load_count = key_count * p.out_embed_dim;
        for (int index = threadIdx.x; index < value_load_count; index += blockDim.x)
        {
            const int j = index / p.out_embed_dim;
            const int o = index - j * p.out_embed_dim;
            tile[j * (p.out_embed_dim + 1) + o] = vptr_base[(size_t)(key_start + j) * p.out_embed_dim + o];
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            const int o = lane + i * 32;
            if (o < p.out_embed_dim)
            {
                float acc0 = output_value0[i] * correction0;
                float acc1 = output_value1[i] * correction1;
                for (int j = 0; j < key_count; j++)
                {
                    const float v = tile[j * (p.out_embed_dim + 1) + o];
                    acc0 = fmaf(probabilities[warp * 64 + j], v, acc0);
                    acc1 = fmaf(probabilities[warp * 64 + 32 + j], v, acc1);
                }
                output_value0[i] = acc0;
                output_value1[i] = acc1;
            }
        }
        __syncthreads();
    }

    float* outptr0 = output + (size_t)head * p.output_cstep + (size_t)row0 * p.out_embed_dim;
    float* outptr1 = output + (size_t)head * p.output_cstep + (size_t)row1 * p.out_embed_dim;
    const float inv_sum0 = 1.f / row_sum0;
    const float inv_sum1 = 1.f / row_sum1;
    #pragma unroll
    for (int i = 0; i < 8; i++)
    {
        const int o = lane + i * 32;
        if (o < p.out_embed_dim)
        {
            outptr0[o] = output_value0[i] * inv_sum0;
            outptr1[o] = output_value1[i] * inv_sum1;
        }
    }
}

static int sdpa_cuda_launch_tiled16_attention(const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                              const CudaMat* attn_mask, CudaMat& output, float scale,
                                              int num_heads_per_group)
{
    if (value.w > 256)
        return 1;
    const int max_dim = query.w > value.w ? query.w : value.w;
    const size_t shared_bytes = ((size_t)32 * (max_dim + 1) + 16 * 32 + 16 * (query.w + 1)) * sizeof(float);
    if (shared_bytes > 48u * 1024u)
        return 1;

    SDPACudaParam p;
    p.src_seqlen = query.h;
    p.dst_seqlen = key.h;
    p.embed_dim = query.w;
    p.out_embed_dim = value.w;
    p.out_start = 0;
    p.out_count = value.w;
    p.num_heads = query.c;
    p.num_heads_per_group = num_heads_per_group;
    p.attn_mask_dims = attn_mask ? attn_mask->dims : 0;
    p.attn_mask_channels = attn_mask ? attn_mask->c : 0;
    p.mask_w = attn_mask ? attn_mask->w : 0;
    p.queries_per_block = 16;
    p.query_cstep = query.cstep;
    p.key_cstep = key.cstep;
    p.value_cstep = value.cstep;
    p.output_cstep = output.cstep;
    p.mask_cstep = attn_mask ? attn_mask->cstep : 0;
    p.scale = scale;
    const int blocks = query.c * (query.h / 16);
    sdpa_tiled16_attention_kernel<<<blocks, 256, shared_bytes, cudaStreamLegacy>>>(
        (const float*)query.gpu_data, (const float*)key.gpu_data, (const float*)value.gpu_data,
        attn_mask ? (const float*)attn_mask->gpu_data : 0, (float*)output.gpu_data, p);
    return sdpa_cuda_check_error();
}

static int sdpa_cuda_launch_tiled_attention(const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                            const CudaMat* attn_mask, CudaMat& output, float scale,
                                            int num_heads_per_group)
{
    if (query.w > 256 || value.w > 256)
        return 1;

    const int queries_per_block = 8;
    const int query_tiles = (query.h + queries_per_block - 1) / queries_per_block;
    const int blocks = query.c * query_tiles;
    const int max_dim = query.w > value.w ? query.w : value.w;
    const size_t shared_bytes = ((size_t)32 * (max_dim + 1) + queries_per_block * 32) * sizeof(float);
    if (shared_bytes > 48u * 1024u)
        return 1;

    SDPACudaParam p;
    p.src_seqlen = query.h;
    p.dst_seqlen = key.h;
    p.embed_dim = query.w;
    p.out_embed_dim = value.w;
    p.out_start = 0;
    p.out_count = value.w;
    p.num_heads = query.c;
    p.num_heads_per_group = num_heads_per_group;
    p.attn_mask_dims = attn_mask ? attn_mask->dims : 0;
    p.attn_mask_channels = attn_mask ? attn_mask->c : 0;
    p.mask_w = attn_mask ? attn_mask->w : 0;
    p.queries_per_block = queries_per_block;
    p.query_cstep = query.cstep;
    p.key_cstep = key.cstep;
    p.value_cstep = value.cstep;
    p.output_cstep = output.cstep;
    p.mask_cstep = attn_mask ? attn_mask->cstep : 0;
    p.scale = scale;

    sdpa_tiled_attention_kernel<<<blocks, queries_per_block * 32, shared_bytes, cudaStreamLegacy>>>(
        (const float*)query.gpu_data, (const float*)key.gpu_data, (const float*)value.gpu_data,
        attn_mask ? (const float*)attn_mask->gpu_data : 0, (float*)output.gpu_data, p);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA SDPA tiled launch failed: %s", cudaGetErrorString(error));
        return -1;
    }
    return 0;
}

// Split long decode rows so multiple blocks work on each head. Each warp
// computes a key dot product using contiguous loads across the head dimension.
static constexpr int decode_keys_per_block = 256;

// Keep BF16 loads and stores byte-compatible with the scalar NCNN conversion.
struct SDPABFloat
{
    unsigned short bits;

    __device__ operator float() const { return __uint_as_float((unsigned int)bits << 16); }
    __device__ void operator=(float value) { bits = (__float_as_uint(value) + 0x8000u) >> 16; }
};

template<typename Storage, typename Mask>
__global__ void sdpa_decode_kernel(const Storage* __restrict__ query,
                                        const Storage* __restrict__ key,
                                        const Storage* __restrict__ value,
                                        const Mask* __restrict__ attn_mask,
                                        float* __restrict__ workspace,
                                        Storage* __restrict__ output,
                                        SDPACudaParam p, int split_count, int row_offset)
{
    const int query_row = row_offset + blockIdx.x / split_count;
    const int head = query_row / p.src_seqlen;
    const int row = query_row % p.src_seqlen;
    const int split = blockIdx.x % split_count;
    const int kv_head = head / p.num_heads_per_group;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int key_start = split * decode_keys_per_block;
    const int key_count = min(decode_keys_per_block, p.dst_seqlen - key_start);
    __shared__ float scores[decode_keys_per_block];
    __shared__ float warp_values[8];
    __shared__ float max_score;

    const Storage* qptr = query + (size_t)head * p.query_cstep + (size_t)row * p.embed_dim;
    const Storage* kptr_base = key + (size_t)kv_head * p.key_cstep + (size_t)key_start * p.embed_dim;
    const Storage* vptr_base = value + (size_t)kv_head * p.value_cstep + (size_t)key_start * p.out_embed_dim;
    const Mask* maskptr = attn_mask ? attn_mask + (size_t)row * p.mask_w + key_start : 0;
    if (maskptr && p.attn_mask_channels > 1)
        maskptr += (size_t)head * p.mask_cstep;

    float row_max = -FLT_MAX;
    for (int j = warp; j < key_count; j += 8)
    {
        const Storage* kptr = kptr_base + (size_t)j * p.embed_dim;
        float dot = 0.f;
        for (int d = lane; d < p.embed_dim; d += 32)
            dot = fmaf(qptr[d], kptr[d], dot);
        dot = sdpa_cuda_warp_sum(dot);
        if (lane == 0)
        {
            const float score = dot * p.scale + (maskptr ? (float)maskptr[j] : 0.f);
            scores[j] = score;
            row_max = fmaxf(row_max, score);
        }
    }

    if (lane == 0)
        warp_values[warp] = row_max;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        float maximum = warp_values[0];
        for (int i = 1; i < 8; i++)
            maximum = fmaxf(maximum, warp_values[i]);
        max_score = maximum;
    }
    __syncthreads();
    row_max = max_score;

    const float weight = threadIdx.x < key_count ? expf(scores[threadIdx.x] - row_max) : 0.f;
    scores[threadIdx.x] = weight;
    const float warp_sum = sdpa_cuda_warp_sum(weight);
    if (lane == 0)
        warp_values[warp] = warp_sum;
    __syncthreads();
    if (threadIdx.x == 0)
    {
        for (int i = 1; i < 8; i++)
            warp_values[0] += warp_values[i];
    }
    __syncthreads();

    Storage* result = output + (size_t)head * p.output_cstep + (size_t)row * p.out_embed_dim;
    float* partial = workspace ? workspace + (size_t)blockIdx.x * (p.out_embed_dim + 2u) : 0;
    if (partial && threadIdx.x == 0)
    {
        partial[0] = row_max;
        partial[1] = warp_values[0];
    }
    for (int o = threadIdx.x; o < p.out_embed_dim; o += blockDim.x)
    {
        float acc = 0.f;
        for (int j = 0; j < key_count; j++)
            acc = fmaf(scores[j], vptr_base[(size_t)j * p.out_embed_dim + o], acc);
        if (partial)
            partial[o + 2] = acc;
        else
            result[o] = acc / warp_values[0];
    }
}

template<typename Storage>
__global__ void sdpa_merge_decode_kernel(const float* __restrict__ workspace,
                                              Storage* __restrict__ output, SDPACudaParam p, int split_count, int row_offset)
{
    const size_t stride = p.out_embed_dim + 2u;
    const float* partial = workspace + (size_t)blockIdx.x * split_count * stride;
    const int query_row = row_offset + blockIdx.x;
    Storage* result = output + (size_t)(query_row / p.src_seqlen) * p.output_cstep + (size_t)(query_row % p.src_seqlen) * p.out_embed_dim;

    __shared__ float row_max;
    __shared__ float row_sum;
    if (threadIdx.x == 0)
    {
        float maximum = -FLT_MAX;
        for (int i = 0; i < split_count; i++)
            maximum = fmaxf(maximum, partial[i * stride]);

        float sum = 0.f;
        for (int i = 0; i < split_count; i++)
            sum += expf(partial[i * stride] - maximum) * partial[i * stride + 1];
        row_max = maximum;
        row_sum = sum;
    }
    __syncthreads();

    for (int o = threadIdx.x; o < p.out_embed_dim; o += blockDim.x)
    {
        float acc = 0.f;
        for (int i = 0; i < split_count; i++)
        {
            const float* part = partial + i * stride;
            acc = fmaf(expf(part[0] - row_max), part[o + 2], acc);
        }
        result[o] = acc / row_sum;
    }
}

static constexpr size_t sdpa_workspace_limit = 64u * 1024u * 1024u;

struct SDPAWorkspace
{
    CudaMat& buffer;
    CudaAllocator* allocator;
};

static bool sdpa_cuda_prepare_workspace(const SDPAWorkspace& scratch, size_t count)
{
    if (count > sdpa_workspace_limit / sizeof(float))
        return false;

    CudaMat& workspace = scratch.buffer;
    if (!workspace.gpu_data || (size_t)workspace.w < count)
    {
        workspace.create((int)count, sizeof(float), scratch.allocator);
        if (!workspace.gpu_data)
        {
            // A failed allocation leaves a CUDA error; the tiled path needs no scratch.
            cudaGetLastError();
            return false;
        }
    }
    return true;
}

template<typename Storage, typename Mask>
static int sdpa_cuda_launch_split_attention(const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                             const CudaMat* attn_mask, CudaMat& output, float scale,
                                             int num_heads_per_group, const SDPAWorkspace& workspace)
{
    const int split_count = (key.h - 1) / decode_keys_per_block + 1;
    const int rows = query.h * query.c;
    int tile_rows = rows;
    float* partial = 0;
    if (split_count > 1)
    {
        const size_t per_row = (size_t)split_count * (value.w + 2u);
        const size_t max_rows = sdpa_workspace_limit / sizeof(float) / per_row;
        tile_rows = max_rows < (size_t)rows ? (int)max_rows : rows;
        if (tile_rows == 0 || !sdpa_cuda_prepare_workspace(workspace, tile_rows * per_row))
            return 1;
        partial = (float*)workspace.buffer.gpu_data;
    }

    SDPACudaParam p;
    p.src_seqlen = query.h;
    p.dst_seqlen = key.h;
    p.embed_dim = query.w;
    p.out_embed_dim = value.w;
    p.out_start = 0;
    p.out_count = value.w;
    p.num_heads = query.c;
    p.num_heads_per_group = num_heads_per_group;
    p.attn_mask_dims = attn_mask ? attn_mask->dims : 0;
    p.attn_mask_channels = attn_mask ? attn_mask->c : 0;
    p.mask_w = attn_mask ? attn_mask->w : 0;
    p.query_cstep = query.cstep;
    p.key_cstep = key.cstep;
    p.value_cstep = value.cstep;
    p.output_cstep = output.cstep;
    p.mask_cstep = attn_mask ? attn_mask->cstep : 0;
    p.scale = scale;
    for (int first = 0; first < rows; first += tile_rows)
    {
        const int count = std::min(tile_rows, rows - first);
        sdpa_decode_kernel<Storage, Mask><<<count * split_count, 256, 0, cudaStreamLegacy>>>(
            (const Storage*)query.gpu_data, (const Storage*)key.gpu_data, (const Storage*)value.gpu_data,
            attn_mask ? (const Mask*)attn_mask->gpu_data : 0, partial, (Storage*)output.gpu_data, p, split_count, first);
        if (sdpa_cuda_check_error() != 0)
            return -1;
        if (partial)
        {
            sdpa_merge_decode_kernel<<<count, 128, 0, cudaStreamLegacy>>>(partial, (Storage*)output.gpu_data, p, split_count, first);
            if (sdpa_cuda_check_error() != 0)
                return -1;
        }
    }
    return 0;
}

template<typename Narrow>
static int sdpa_cuda_launch_storage(const CudaMat& query, const CudaMat& key, const CudaMat& value, const CudaMat* mask,
                                    CudaMat& output, float scale, int heads_per_group, const SDPAWorkspace& workspace)
{
    // QK and PV reductions, exponentials and normalization stay in FP32 for either
    // arithmetic setting. Even a single legal FP16 query/key product can exceed 65504.
    if (query.elemsize == 4u)
        return sdpa_cuda_launch_split_attention<float, Narrow>(query, key, value, mask, output, scale, heads_per_group, workspace);
    if (mask && mask->elemsize == 4u)
        return sdpa_cuda_launch_split_attention<Narrow, float>(query, key, value, mask, output, scale, heads_per_group, workspace);
    return sdpa_cuda_launch_split_attention<Narrow, Narrow>(query, key, value, mask, output, scale, heads_per_group, workspace);
}

// Let one warp own the score row, avoiding two block reductions.
// Bound register use at 32 floats per lane, then switch to block reductions.
template<int values_per_thread>
__global__ void sdpa_softmax_warp_kernel(float* __restrict__ scores,
                                               int rows, int dst_seqlen, float scale)
{
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows)
        return;

    const int lane = threadIdx.x & 31;
    float* scoreptr = scores + (size_t)row * dst_seqlen;
    float values[values_per_thread];
    float maximum = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        const int column = lane + i * 32;
        values[i] = column < dst_seqlen ? scoreptr[column] * scale : -FLT_MAX;
        maximum = fmaxf(maximum, values[i]);
    }
    maximum = __shfl_sync(0xffffffffu, sdpa_cuda_warp_max(maximum), 0);

    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        if (lane + i * 32 < dst_seqlen)
            values[i] = values_per_thread == 4 ? expf(values[i] - maximum) : __expf(values[i] - maximum);
        else
            values[i] = 0.f;
        sum += values[i];
    }
    const float inv_sum = 1.f / __shfl_sync(0xffffffffu, sdpa_cuda_warp_sum(sum), 0);
    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        const int column = lane + i * 32;
        if (column < dst_seqlen)
            scoreptr[column] = values[i] * inv_sum;
    }
}

// Keep scores and exponentials in registers until the row is normalized.
template<int threads, int values_per_thread>
__global__ void sdpa_softmax_rows_kernel(float* __restrict__ scores, int cols, float scale)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float* row = scores + (size_t)blockIdx.x * cols;

    const int warps = threads / 32;
    __shared__ float warp_values[warps];
    __shared__ float maximum;
    __shared__ float inv_sum;
    float values[values_per_thread];
    float local_max = -FLT_MAX;

    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        const int column = threadIdx.x + i * threads;
        values[i] = column < cols ? row[column] * scale : -FLT_MAX;
        local_max = fmaxf(local_max, values[i]);
    }
    local_max = sdpa_cuda_warp_max(local_max);
    if (lane == 0)
        warp_values[warp] = local_max;
    __syncthreads();
    if (warp == 0)
    {
        const float warp_max = sdpa_cuda_warp_max(lane < warps ? warp_values[lane] : -FLT_MAX);
        if (lane == 0)
            maximum = warp_max;
    }
    __syncthreads();

    float local_sum = 0.f;
    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        values[i] = threadIdx.x + i * threads < cols ? __expf(values[i] - maximum) : 0.f;
        local_sum += values[i];
    }
    local_sum = sdpa_cuda_warp_sum(local_sum);
    if (lane == 0)
        warp_values[warp] = local_sum;
    __syncthreads();
    if (warp == 0)
    {
        const float warp_sum = sdpa_cuda_warp_sum(lane < warps ? warp_values[lane] : 0.f);
        if (lane == 0)
            inv_sum = 1.f / warp_sum;
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        const int column = threadIdx.x + i * threads;
        if (column < cols)
            row[column] = values[i] * inv_sum;
    }
}

static int sdpa_cuda_check_error()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static int sdpa_cuda_launch_attention(const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                      const CudaMat* attn_mask, CudaMat& output, float scale,
                                      int num_heads_per_group)
{
    const int row_count = query.h * query.c;
    const int warps_per_block = 8;
    const int threads_per_block = warps_per_block * 32;
    const int blocks = (row_count + warps_per_block - 1) / warps_per_block;

    SDPACudaParam p;
    p.src_seqlen = query.h;
    p.dst_seqlen = key.h;
    p.embed_dim = query.w;
    p.out_embed_dim = value.w;
    p.out_start = 0;
    p.out_count = 0;
    p.num_heads = query.c;
    p.num_heads_per_group = num_heads_per_group;
    p.attn_mask_dims = attn_mask ? attn_mask->dims : 0;
    p.attn_mask_channels = attn_mask ? attn_mask->c : 0;
    p.mask_w = attn_mask ? attn_mask->w : 0;
    p.query_cstep = query.cstep;
    p.key_cstep = key.cstep;
    p.value_cstep = value.cstep;
    p.output_cstep = output.cstep;
    p.mask_cstep = attn_mask ? attn_mask->cstep : 0;
    p.scale = scale;

    for (int out_start = 0; out_start < value.w; out_start += 256)
    {
        p.out_start = out_start;
        p.out_count = value.w - out_start < 256 ? value.w - out_start : 256;
        sdpa_attention_kernel<<<blocks, threads_per_block, 0, cudaStreamLegacy>>>(
            (const float*)query.gpu_data, (const float*)key.gpu_data, (const float*)value.gpu_data,
            attn_mask ? (const float*)attn_mask->gpu_data : 0, (float*)output.gpu_data, p);
        if (sdpa_cuda_check_error() != 0)
            return -1;
    }

    return 0;
}

static cublasStatus_t sdpa_cuda_sgemm(cublasHandle_t handle, cublasOperation_t trans_a,
                                      int m, int n, int k, const float* alpha,
                                      const float* a, int lda, long long stride_a,
                                      const float* b, int ldb, long long stride_b, const float* beta,
                                      float* c, int ldc, long long stride_c, int groups)
{
    if (groups == 1)
        return cublasSgemm(handle, trans_a, CUBLAS_OP_N, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);

    return cublasSgemmStridedBatched(handle, trans_a, CUBLAS_OP_N, m, n, k, alpha,
                                    a, lda, stride_a, b, ldb, stride_b, beta, c, ldc, stride_c, groups);
}

// Convert a contiguous set of KV groups once per prefill. Every query in the
// group then reuses the same FP32 keys and values in both matrix products.
__global__ void sdpa_expand_qkv_kernel(const unsigned short* query, const unsigned short* key, const unsigned short* value,
                                       float* dst, int query_count, int key_count, int total, bool bf16)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;

    unsigned short bits;
    if (i < query_count)
        bits = query[i];
    else if (i < query_count + key_count)
        bits = key[i - query_count];
    else
        bits = value[i - query_count - key_count];
    dst[i] = bf16 ? (float)SDPABFloat{bits} : __half2float(__ushort_as_half(bits));
}

__global__ void sdpa_store_output_kernel(const float* src, unsigned short* dst, int count, bool bf16)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    if (bf16)
    {
        SDPABFloat result;
        result = src[i];
        dst[i] = result.bits;
    }
    else
    {
        dst[i] = __half_as_ushort(__float2half_rn(src[i]));
    }
}

// One block shares a 32-key tile across four warps of 16 query rows.
// No attention scores or partial results are written to global memory.
#if __CUDA_ARCH__ >= 800
template<int Dim>
static __device__ __forceinline__ unsigned int sdpa_flash_address(uint4* tile, int row, int vector)
{
    // Each 8 x 8 matrix occupies distinct banks for ldmatrix.
    return (unsigned int)__cvta_generic_to_shared(tile + row * (Dim / 8) + (vector ^ (row & 7)));
}

template<int Dim>
static __device__ __forceinline__ void sdpa_flash_copy(uint4* tile, const unsigned short* src, int length, int width)
{
    #pragma unroll
    for (int i = 0; i < 32 * (Dim / 8); i += 128)
    {
        const int index = i + threadIdx.x;
        const int row = index / (Dim / 8);
        const int col = index % (Dim / 8);
        const unsigned int dst = sdpa_flash_address<Dim>(tile, row, col);
        const bool valid = row < length && col * 8 < width;
        const uint4* ptr = reinterpret_cast<const uint4*>(src) + (valid ? row * (width / 8) + col : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" : : "r"(dst), "l"(ptr), "r"(valid ? 16 : 0) : "memory");
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
}

template<bool BF16>
static __device__ __forceinline__ void sdpa_flash_mma(float* d, const unsigned int* a, unsigned int b0, unsigned int b1)
{
    if (BF16)
    {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
    else
    {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    }
}

// Keep both the rounded probability and its residual for PV.
template<bool BF16>
static __device__ __forceinline__ unsigned int sdpa_flash_pair(float x, float y)
{
    unsigned int bits;
    if (BF16)
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    else
        asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    return bits;
}

template<bool BF16>
static __device__ __forceinline__ void sdpa_flash_probability(float x, float y, float scale, unsigned int& hi, unsigned int& lo)
{
    x *= scale;
    y *= scale;
    hi = sdpa_flash_pair<BF16>(x, y);
    const float a = BF16 ? __uint_as_float(hi << 16) : __half2float(__ushort_as_half((unsigned short)hi));
    const float b = BF16 ? __uint_as_float(hi & 0xffff0000u) : __half2float(__ushort_as_half((unsigned short)(hi >> 16)));
    lo = sdpa_flash_pair<BF16>(x - a, y - b);
}
#endif // __CUDA_ARCH__ >= 800

template<int Dim, bool BF16, bool Padded>
static __global__ void sdpa_flash_kernel(const unsigned short* __restrict__ query, const unsigned short* __restrict__ key,
                                          const unsigned short* __restrict__ value, unsigned short* __restrict__ output, SDPACudaParam p)
{
#if __CUDA_ARCH__ >= 800
    __shared__ uint4 ktile[32 * (Dim / 8)];
    __shared__ uint4 vtile[32 * (Dim / 8)];
    const int head = blockIdx.y;
    const int kv_head = head / p.num_heads_per_group;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 64 + (threadIdx.x / 32) * 16 + lane / 4;
    const int pair = lane & 3;
    // Only the shared tiles and fragments are padded. Global strides stay native.
    const int qk_width = Padded ? p.embed_dim : Dim;
    const int v_width = Padded ? p.out_embed_dim : Dim;
    const unsigned short* q = query + (size_t)head * p.query_cstep;
    const unsigned short* k = key + (size_t)kv_head * p.key_cstep;
    const unsigned short* v = value + (size_t)kv_head * p.value_cstep;
    unsigned int qa[Dim / 16][4];
    #pragma unroll
    for (int r = 0; r < 2; r++)
    {
        const int index = min(row + r * 8, p.src_seqlen - 1);
        const unsigned int* qr = reinterpret_cast<const unsigned int*>(q + (size_t)index * qk_width);
        #pragma unroll
        for (int d = 0; d < Dim / 16; d++)
        {
            qa[d][r] = d * 16 < qk_width ? qr[d * 8 + pair] : 0;
            qa[d][r + 2] = d * 16 + 8 < qk_width ? qr[d * 8 + pair + 4] : 0;
        }
    }

    float maximum[2] = {-FLT_MAX, -FLT_MAX};
    float denominator[2] = {};
    float acc[Dim / 8][4] = {};
    // Power-of-two scaling avoids overflowing the unnormalized BF16 value
    // sum and keeps small FP16 probabilities representable until normalization.
    const float probability_scale = BF16 ? ldexpf(1.f, __clz(p.dst_seqlen) - 32) : 32768.f;
    sdpa_flash_copy<Dim>(ktile, k, p.dst_seqlen, qk_width);
    for (int start = 0; start < p.dst_seqlen; start += 32)
    {
        const int length = p.dst_seqlen - start;
        asm volatile("cp.async.wait_group 0;" : : : "memory");
        __syncthreads();
        sdpa_flash_copy<Dim>(vtile, v + (size_t)start * v_width, length, v_width);
        float scores[4][4] = {};
        #pragma unroll
        for (int d = 0; d < Dim / 16; d++)
        {
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                const unsigned int addr = sdpa_flash_address<Dim>(ktile, j * 8 + (lane & 7), d * 2 + ((lane >> 3) & 1));
                unsigned int b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                sdpa_flash_mma<BF16>(scores[j], qa[d], b0, b1);
            }
        }

        asm volatile("cp.async.wait_group 0;" : : : "memory");
        __syncthreads();
        if (length > 32)
            sdpa_flash_copy<Dim>(ktile, k + (size_t)(start + 32) * qk_width, length - 32, qk_width);

        // Four lanes hold a row of eight scores for each MMA fragment.
        // Rescale the previous numerator and denominator to the new maximum.
        #pragma unroll
        for (int r = 0; r < 2; r++)
        {
            float m = maximum[r];
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                #pragma unroll
                for (int t = 0; t < 2; t++)
                {
                    float& score = scores[j][2 * r + t];
                    score = j * 8 + 2 * pair + t < length ? score * p.scale : -INFINITY;
                    m = fmaxf(m, score);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float correction = expf(maximum[r] - m);
            maximum[r] = m;
            float partial = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; j++)
            {
                #pragma unroll
                for (int t = 0; t < 2; t++)
                {
                    float& score = scores[j][2 * r + t];
                    score = expf(score - m);
                    partial += score;
                }
            }
            denominator[r] = denominator[r] * correction + partial;
            #pragma unroll
            for (int d = 0; d < Dim / 8; d++)
            {
                acc[d][2 * r] *= correction;
                acc[d][2 * r + 1] *= correction;
            }
        }

        #pragma unroll
        for (int j = 0; j < 2; j++)
        {
            unsigned int hi[4], lo[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const float* x = scores[2 * j + i / 2] + (i & 1) * 2;
                sdpa_flash_probability<BF16>(x[0], x[1], probability_scale, hi[i], lo[i]);
            }
            #pragma unroll
            for (int d = 0; d < Dim / 8; d++)
            {
                const unsigned int addr = sdpa_flash_address<Dim>(vtile, j * 16 + (lane & 15), d);
                unsigned int b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(addr) : "memory");
                sdpa_flash_mma<BF16>(acc[d], hi, b0, b1);
                sdpa_flash_mma<BF16>(acc[d], lo, b0, b1);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 2; r++)
    {
        float sum = denominator[r];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if (row + r * 8 >= p.src_seqlen)
            continue;
        const float norm = 1.f / (sum * probability_scale);
        unsigned short* dst = output + (size_t)head * p.output_cstep + (size_t)(row + r * 8) * v_width;
        #pragma unroll
        for (int d = 0; d < Dim / 8; d++)
        {
            if (d * 8 >= v_width)
                continue;
            #pragma unroll
            for (int t = 0; t < 2; t++)
            {
                const float result = acc[d][r * 2 + t] * norm;
                SDPABFloat bf;
                bf = result;
                dst[d * 8 + 2 * pair + t] = BF16 ? bf.bits : __half_as_ushort(__float2half_rn(result));
            }
        }
    }
#endif // __CUDA_ARCH__ >= 800
}

template<int Dim, bool BF16, bool Padded = false>
static int sdpa_cuda_launch_flash(const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                  CudaMat& output, float scale, int heads_per_group)
{
    int device;
    cudaError_t err = cudaGetDevice(&device);
    static thread_local int last_device = -1;
    static thread_local bool available = false;
    if (err == cudaSuccess && device != last_device)
    {
        // A newer GPU may still be using a pre-Ampere PTX image.
        cudaFuncAttributes attr;
        err = cudaFuncGetAttributes(&attr, sdpa_flash_kernel<Dim, BF16, Padded>);
        if (err == cudaSuccess)
        {
            available = attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
            last_device = device;
        }
    }
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  query flash kernel capability  %s", cudaGetErrorString(err));
        return -1;
    }
    if (!available)
        return 1;

    SDPACudaParam p = {};
    p.src_seqlen = query.h;
    p.dst_seqlen = key.h;
    p.embed_dim = query.w;
    p.out_embed_dim = value.w;
    p.num_heads_per_group = heads_per_group;
    p.query_cstep = query.cstep;
    p.key_cstep = key.cstep;
    p.value_cstep = value.cstep;
    p.output_cstep = output.cstep;
    p.scale = scale;
    const int threads_per_block = 128;
    const dim3 blocks_per_grid((query.h - 1) / 64 + 1, query.c);
    sdpa_flash_kernel<Dim, BF16, Padded><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
        static_cast<const unsigned short*>(query.gpu_data), static_cast<const unsigned short*>(key.gpu_data),
        static_cast<const unsigned short*>(value.gpu_data), static_cast<unsigned short*>(output.gpu_data), p);
    return sdpa_cuda_check_error();
}

static int sdpa_cuda_launch_cublas_attention(const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                             CudaMat& output, float scale, int num_heads_per_group,
                                             const SDPAWorkspace& workspace, void*& handle_ptr, bool bf16)
{
    const int src_seqlen = query.h;
    const int dst_seqlen = key.h;
    const int embed_dim = query.w;
    const int out_embed_dim = value.w;
    const int num_groups = key.c;

    if (dst_seqlen > 4096 || query.cstep != (size_t)src_seqlen * embed_dim
            || key.cstep != (size_t)dst_seqlen * embed_dim || value.cstep != (size_t)dst_seqlen * out_embed_dim
            || output.cstep != (size_t)src_seqlen * out_embed_dim)
        return 1;

    // Each tile completes QK, softmax and PV before reusing score storage.
    const size_t tile_score_limit = sdpa_workspace_limit / (2 * sizeof(float));
    const int query_columns = src_seqlen * num_heads_per_group;
    const int max_rows = (int)(tile_score_limit / dst_seqlen);
    int tile_groups = dst_seqlen > 1024 ? 1 : std::min(num_groups, max_rows);
    const size_t query_stride = query.cstep * num_heads_per_group;
    const size_t output_stride = output.cstep * num_heads_per_group;
    // QK finishes before PV on the same stream. With equal widths PV can reuse
    // the consumed Q columns without touching any later tile or another group.
    const bool reuse_query = embed_dim == out_embed_dim;
    size_t staging_stride = 0;
    if (query.elemsize == 2u)
    {
        staging_stride = query_stride + key.cstep + value.cstep + (reuse_query ? 0 : output_stride);
        // Reserve the other half of the workspace for converted Q/K/V and output.
        const int max_groups = (int)(tile_score_limit / staging_stride);
        if (!max_groups)
            return 1;
        tile_groups = std::min(tile_groups, max_groups);
    }
    const int max_columns = max_rows / tile_groups;
    const int tile_columns = std::min(query_columns, max_columns);
    const size_t score_count = (size_t)tile_groups * tile_columns * dst_seqlen;
    if (!sdpa_cuda_prepare_workspace(workspace, score_count + tile_groups * staging_stride))
        return 1;

    if (!handle_ptr)
    {
        cublasHandle_t created = 0;
        cublasStatus_t status = cublasCreate(&created);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA SDPA forward failed  cublasCreate returned %d", (int)status);
            return -1;
        }
        status = cublasSetStream(created, cudaStreamLegacy);
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasSetPointerMode(created, CUBLAS_POINTER_MODE_HOST);
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasSetMathMode(created, CUBLAS_PEDANTIC_MATH);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA SDPA forward failed  cuBLAS FP32 setup returned %d", (int)status);
            const cublasStatus_t cleanup = cublasDestroy(created);
            if (cleanup != CUBLAS_STATUS_SUCCESS)
                NCNN_LOGE("  *  CUDA SDPA forward failed  cublasDestroy returned %d", (int)cleanup);
            return -1;
        }
        handle_ptr = created;
    }
    cublasHandle_t handle = (cublasHandle_t)handle_ptr;

    const float alpha = 1.f;
    const float beta = 0.f;
    float* scores = static_cast<float*>(workspace.buffer.gpu_data);
    const int threads_per_block = 256;

    for (int group = 0; group < num_groups; group += tile_groups)
    {
        const int groups = num_groups - group < tile_groups ? num_groups - group : tile_groups;
        const float* group_queries;
        const float* group_keys;
        const float* group_values;
        float* group_outputs;
        if (query.elemsize == 2u)
        {
            float* staging = scores + score_count;
            const int query_count = (int)(groups * query_stride);
            const int key_count = (int)(groups * key.cstep);
            const int total = query_count + key_count + (int)(groups * value.cstep);
            const int blocks_per_grid = (total + threads_per_block - 1) / threads_per_block;
            sdpa_expand_qkv_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                static_cast<const unsigned short*>(query.gpu_data) + group * query_stride,
                static_cast<const unsigned short*>(key.gpu_data) + group * key.cstep,
                static_cast<const unsigned short*>(value.gpu_data) + group * value.cstep,
                staging, query_count, key_count, total, bf16);
            if (sdpa_cuda_check_error() != 0)
                return -1;
            group_queries = staging;
            group_keys = staging + query_count;
            group_values = group_keys + key_count;
            group_outputs = reuse_query ? staging : staging + total;
        }
        else
        {
            group_queries = static_cast<const float*>(query.gpu_data) + group * query_stride;
            group_keys = static_cast<const float*>(key.gpu_data) + group * key.cstep;
            group_values = static_cast<const float*>(value.gpu_data) + group * value.cstep;
            group_outputs = static_cast<float*>(output.gpu_data) + group * output_stride;
        }

        for (int column = 0; column < query_columns; column += tile_columns)
        {
            const int columns = query_columns - column < tile_columns ? query_columns - column : tile_columns;
            const long long score_stride = (long long)columns * dst_seqlen;
            const float* queries = group_queries + (size_t)column * embed_dim;
            float* outputs = group_outputs + (size_t)column * out_embed_dim;

            cublasStatus_t status = sdpa_cuda_sgemm(
                handle, CUBLAS_OP_T, dst_seqlen, columns, embed_dim, &alpha,
                group_keys, embed_dim, key.cstep, queries, embed_dim, query_stride, &beta,
                scores, dst_seqlen, score_stride, groups);
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                NCNN_LOGE("  *  CUDA SDPA forward failed  cuBLAS QK failed (%d)", (int)status);
                return -1;
            }

            const int rows = groups * columns;
            if (dst_seqlen <= 1024)
            {
                const int threads_per_block = 128;
                const int blocks_per_grid = (rows + 3) / 4;
                if (dst_seqlen <= 128)
                    sdpa_softmax_warp_kernel<4><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(scores, rows, dst_seqlen, scale);
                else if (dst_seqlen <= 256)
                    sdpa_softmax_warp_kernel<8><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(scores, rows, dst_seqlen, scale);
                else if (dst_seqlen <= 512)
                    sdpa_softmax_warp_kernel<16><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(scores, rows, dst_seqlen, scale);
                else
                    sdpa_softmax_warp_kernel<32><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(scores, rows, dst_seqlen, scale);
            }
            else if (dst_seqlen <= 2048)
            {
                sdpa_softmax_rows_kernel<128, 16><<<rows, 128, 0, cudaStreamLegacy>>>(scores, dst_seqlen, scale);
            }
            else
            {
                sdpa_softmax_rows_kernel<256, 16><<<rows, 256, 0, cudaStreamLegacy>>>(scores, dst_seqlen, scale);
            }
            if (sdpa_cuda_check_error() != 0)
                return -1;

            status = sdpa_cuda_sgemm(
                handle, CUBLAS_OP_N, out_embed_dim, columns, dst_seqlen, &alpha,
                group_values, out_embed_dim, value.cstep, scores, dst_seqlen, score_stride, &beta,
                outputs, out_embed_dim, output_stride, groups);
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                NCNN_LOGE("  *  CUDA SDPA forward failed  cuBLAS PV failed (%d)", (int)status);
                return -1;
            }
        }

        if (query.elemsize == 2u)
        {
            const int output_count = (int)(groups * output_stride);
            const int blocks_per_grid = (output_count + threads_per_block - 1) / threads_per_block;
            sdpa_store_output_kernel<<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                group_outputs, static_cast<unsigned short*>(output.gpu_data) + group * output_stride, output_count, bf16);
            if (sdpa_cuda_check_error() != 0)
                return -1;
        }
    }
    return 0;
}

void sdpa_cuda_destroy_cublas(void* cublas_handle)
{
    if (cublas_handle)
    {
        // Only the legacy stream uses this handle. Wait before releasing it.
        const cudaError_t err = cudaStreamSynchronize(cudaStreamLegacy);
        if (err != cudaSuccess)
            NCNN_LOGE("  *  CUDA SDPA teardown failed  stream synchronization failed  %s", cudaGetErrorString(err));
        const cublasStatus_t status = cublasDestroy((cublasHandle_t)cublas_handle);
        if (status != CUBLAS_STATUS_SUCCESS)
            NCNN_LOGE("  *  CUDA SDPA teardown failed  cublasDestroy returned %d", (int)status);
    }
}

template<typename Storage>
__global__ void sdpa_append_kernel(Storage* __restrict__ destination, const Storage* __restrict__ source,
                                        int row_count, int row_size, size_t destination_cstep,
                                        size_t source_cstep, int destination_row_offset, int channels)
{
    const size_t total = (size_t)row_count * row_size * channels;
    for (size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += blockDim.x * gridDim.x)
    {
        const size_t column = index % row_size;
        const size_t t0 = index / row_size;
        const size_t row = t0 % row_count;
        const size_t channel = t0 / row_count;
        destination[(size_t)channel * destination_cstep + (size_t)(destination_row_offset + row) * row_size + column]
            = source[(size_t)channel * source_cstep + (size_t)row * row_size + column];
    }
}

static int sdpa_cuda_append(CudaMat& destination, const CudaMat& source, int destination_row_offset)
{
    const size_t total = (size_t)source.h * source.w * source.c;
    const int threads = 256;
    const size_t required_blocks = (total + threads - 1) / threads;
    const int blocks = required_blocks > 4096 ? 4096 : (int)required_blocks;
    if (source.elemsize == 2u)
        sdpa_append_kernel<<<blocks, threads, 0, cudaStreamLegacy>>>(
            (unsigned short*)destination.gpu_data, (const unsigned short*)source.gpu_data, source.h, source.w,
            destination.cstep, source.cstep, destination_row_offset, source.c);
    else
        sdpa_append_kernel<<<blocks, threads, 0, cudaStreamLegacy>>>(
            (float*)destination.gpu_data, (const float*)source.gpu_data, source.h, source.w,
            destination.cstep, source.cstep, destination_row_offset, source.c);
    return sdpa_cuda_check_error();
}

int SDPA_cuda::create_or_grow_cuda_cache(const CudaMat& cache, CudaMat& new_cache, int new_seqlen,
                                        int num_kv_heads, int head_dim, size_t elemsize, const Option& opt)
{
    CudaAllocator* allocator = opt.kvcache_cudaallocator;
    const int output_capacity = !new_cache.empty() && new_cache.allocator == allocator ? (int)(new_cache.cstep / new_cache.w) : 0;
    if (output_capacity >= new_seqlen && new_cache.w == head_dim && new_cache.c == num_kv_heads && new_cache.elemsize == elemsize
            && new_cache.gpu_data != cache.gpu_data)
    {
        if (!cache.empty())
        {
            const int copy_ret = sdpa_cuda_append(new_cache, cache, 0);
            if (copy_ret != 0)
                return copy_ret;
        }
        new_cache.h = new_seqlen;
        return 0;
    }

    const int current_capacity = !cache.empty() && cache.allocator == allocator ? (int)(cache.cstep / cache.w) : 0;
    if (current_capacity && new_seqlen <= current_capacity)
    {
        new_cache = cache;
        new_cache.h = new_seqlen;
        return 0;
    }

    const int capacity = kvcache_capacity(current_capacity, new_seqlen, opt.kvcache_max_seqlen_hint);
    CudaMat grown;
    grown.create(head_dim, capacity, num_kv_heads, elemsize, allocator);
    if (grown.empty())
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  KV cache allocation failed for %d rows", capacity);
        return -100;
    }

    if (!cache.empty())
    {
        const int copy_ret = sdpa_cuda_append(grown, cache, 0);
        if (copy_ret != 0)
            return copy_ret;
    }

    grown.h = new_seqlen;
    new_cache = grown;
    return 0;
}

int SDPA_cuda::sdpa_cuda(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
                            const Option& opt) const
{
    const CudaMat& query = input_blobs[0];
    const CudaMat& cur_key = input_blobs[1];
    const CudaMat& cur_value = input_blobs[2];
    const CudaMat* mask = attn_mask ? &input_blobs[3] : 0;
    const CudaMat* past_key = kv_cache ? &input_blobs[attn_mask ? 4 : 3] : 0;
    const CudaMat* past_value = kv_cache ? &input_blobs[attn_mask ? 5 : 4] : 0;

    if (query.dims != 3 || cur_key.dims != 3 || cur_value.dims != 3
            || query.w <= 0 || query.h <= 0 || query.c <= 0
            || cur_key.h <= 0 || cur_key.c <= 0 || cur_value.w <= 0 || cur_value.h <= 0 || cur_value.c <= 0)
        return -1;
    if (query.w != cur_key.w || cur_key.h != cur_value.h || cur_key.c != cur_value.c
            || query.c % cur_key.c != 0)
        return -1;
    const bool past_cache_empty = kv_cache && past_key->empty() && past_value->empty();
    const int past_seqlen = kv_cache && !past_cache_empty ? past_key->h : 0;
    if (past_seqlen < 0 || cur_key.h > INT_MAX - past_seqlen)
        return -1;
    const int dst_seqlen = past_seqlen + cur_key.h;
    if (mask && (mask->dims < 2 || mask->dims > 3 || mask->w < dst_seqlen || mask->h < query.h
                 || (mask->c != 1 && mask->c != query.c)))
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  mask must cover all %d query rows and %d key rows", query.h, dst_seqlen);
        return -1;
    }
    if (kv_cache && !past_cache_empty
            && (past_key->dims != 3 || past_value->dims != 3
                || past_key->w != query.w || past_value->w != cur_value.w
                || past_key->c != cur_key.c || past_value->c != cur_value.c
                || past_key->h != past_value->h))
        return -1;

    CudaMat key = cur_key;
    CudaMat value = cur_value;
    if (kv_cache)
    {
        CudaMat& cached_key = output_blobs[1];
        CudaMat& cached_value = output_blobs[2];
        int ret = create_or_grow_cuda_cache(*past_key, cached_key, dst_seqlen, cur_key.c, query.w, query.elemsize, opt);
        if (ret != 0)
            return ret;
        ret = create_or_grow_cuda_cache(*past_value, cached_value, dst_seqlen, cur_value.c, cur_value.w, cur_value.elemsize, opt);
        if (ret != 0)
            return ret;

        ret = sdpa_cuda_append(cached_key, cur_key, past_seqlen);
        if (ret != 0)
            return ret;
        ret = sdpa_cuda_append(cached_value, cur_value, past_seqlen);
        if (ret != 0)
            return ret;

        key = cached_key;
        value = cached_value;
    }

    // A caller-supplied workspace allocator need only outlive this forward.
    // Cache the legacy allocation only when no allocator was provided.
    CudaMat local_workspace;
    const SDPAWorkspace workspace = {opt.workspace_cudaallocator ? local_workspace : workspace_cuda, opt.workspace_cudaallocator};
    const float actual_scale = scale == 0.f ? (float)(1.0 / sqrt((double)query.w)) : scale;
    if (query.elemsize == 2u || (mask && mask->elemsize == 2u))
    {
        const int heads_per_group = query.c / key.c;
        if (!mask && !kv_cache && query.h >= 64 && key.h >= 64 && key.h <= INT_MAX - 31 && query.c <= 65535
                && query.w >= 64 && query.w <= 128 && value.w >= 64 && value.w <= 128 && ((query.w | value.w) & 7) == 0
                && ((query.cstep | key.cstep | value.cstep | output_blobs[0].cstep) & 7) == 0
                && (((uintptr_t)query.gpu_data | (uintptr_t)key.gpu_data | (uintptr_t)value.gpu_data | (uintptr_t)output_blobs[0].gpu_data) & 15) == 0)
        {
            int ret;
            if (query.w == 128 && value.w == 128)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<128, true>(query, key, value, output_blobs[0], actual_scale, heads_per_group)
                    : sdpa_cuda_launch_flash<128, false>(query, key, value, output_blobs[0], actual_scale, heads_per_group);
            else if (query.w == 64 && value.w == 64)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<64, true>(query, key, value, output_blobs[0], actual_scale, heads_per_group)
                    : sdpa_cuda_launch_flash<64, false>(query, key, value, output_blobs[0], actual_scale, heads_per_group);
            else
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<128, true, true>(query, key, value, output_blobs[0], actual_scale, heads_per_group)
                    : sdpa_cuda_launch_flash<128, false, true>(query, key, value, output_blobs[0], actual_scale, heads_per_group);
            if (ret != 1)
                return ret;
        }

        // A small prefill takes less time in the fused kernel than casting four tensors.
        if (!mask && query.h >= 96 && key.h >= 96 && query.w >= 64 && value.w >= 64
                && (size_t)query.h * query.c * key.h >= 256u * 1024u)
        {
            const int cublas_ret = sdpa_cuda_launch_cublas_attention(
                query, key, value, output_blobs[0], actual_scale, heads_per_group, workspace, cublas_handle_cuda, opt.use_bf16_storage);
            if (cublas_ret != 1)
                return cublas_ret;
        }
        int ret = opt.use_bf16_storage
                ? sdpa_cuda_launch_storage<SDPABFloat>(query, key, value, mask, output_blobs[0], actual_scale, heads_per_group, workspace)
                : sdpa_cuda_launch_storage<__half>(query, key, value, mask, output_blobs[0], actual_scale, heads_per_group, workspace);
        return ret == 1 ? -100 : ret;
    }
    if (query.h == 1)
    {
        const int decode_ret = sdpa_cuda_launch_split_attention<float, float>(
            query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c, workspace);
        if (decode_ret != 1)
            return decode_ret;
    }
    // Short rows fit in two key tiles. Fuse both products with softmax to
    // avoid the launch and intermediate traffic of three separate operations.
    const bool short_prefill = query.h <= 64 && query.h % 16 == 0 && key.h <= 64 && query.w <= 128 && value.w <= 128;
    if (!mask && !short_prefill && query.h >= 48 && key.h >= 48 && query.w >= 64 && value.w >= 64)
    {
        const int cublas_ret = sdpa_cuda_launch_cublas_attention(
            query, key, value, output_blobs[0], actual_scale, query.c / cur_key.c, workspace, cublas_handle_cuda, false);
        if (cublas_ret != 1)
            return cublas_ret;
    }
    if (query.h >= 16 && query.h % 16 == 0)
    {
        const int tiled16_ret = sdpa_cuda_launch_tiled16_attention(
            query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c);
        if (tiled16_ret != 1)
            return tiled16_ret;
    }
    const int tiled_ret = sdpa_cuda_launch_tiled_attention(
        query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c);
    if (tiled_ret != 1)
        return tiled_ret;
    return sdpa_cuda_launch_attention(query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c);
}

} // namespace ncnn

#endif // NCNN_CUDA
