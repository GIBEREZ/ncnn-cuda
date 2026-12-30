// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "sdpa_cuda.h"

#if NCNN_CUDA

#include "command.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace ncnn {

static int sdpa_cuda_check_error();

static thread_local const char* sdpa_algorithm = "none";

const char* sdpa_cuda_last_algorithm()
{
    return sdpa_algorithm;
}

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
    const void* flash_mask;
    const int2* mask_ranges;
    bool mask_fp32;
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

template<int Dim>
__global__ void sdpa_tiled16_attention_kernel(const float* __restrict__ query,
                                                   const float* __restrict__ key,
                                                   const float* __restrict__ value,
                                                   const float* __restrict__ attn_mask,
                                                   float* __restrict__ output,
                                                   SDPACudaParam p)
{
    if (Dim)
        p.embed_dim = p.out_embed_dim = Dim;

    constexpr int queries_per_block = 16;
    constexpr int keys_per_tile = 32;
    extern __shared__ float shared[];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int max_dim = p.embed_dim > p.out_embed_dim ? p.embed_dim : p.out_embed_dim;
    float* tile = shared;
    float* query_shared = tile + keys_per_tile * (max_dim + 1);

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
            // Independent partial sums avoid a head-width FMA dependency chain.
            constexpr int parts = Dim ? 4 : 1;
            float dot0[parts] = {};
            float dot1[parts] = {};
            for (int d = 0; d < p.embed_dim; d += parts)
            {
                #pragma unroll
                for (int i = 0; i < parts; i++)
                {
                    const float kval = tile[lane * (p.embed_dim + 1) + d + i];
                    dot0[i] = fmaf(qptr0[d + i], kval, dot0[i]);
                    dot1[i] = fmaf(qptr1[d + i], kval, dot1[i]);
                }
            }
            #pragma unroll
            for (int i = 1; i < parts; i++)
            {
                dot0[0] += dot0[i];
                dot1[0] += dot1[i];
            }
            score0 = dot0[0] * p.scale;
            score1 = dot1[0] * p.scale;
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

        __syncthreads();
        const int value_load_count = key_count * p.out_embed_dim;
        for (int index = threadIdx.x; index < value_load_count; index += blockDim.x)
        {
            const int j = index / p.out_embed_dim;
            const int o = index - j * p.out_embed_dim;
            tile[j * (p.out_embed_dim + 1) + o] = vptr_base[(size_t)(key_start + j) * p.out_embed_dim + o];
        }
        __syncthreads();

        // Reuse both probabilities over the entire output fragment.
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            output_value0[i] *= correction0;
            output_value1[i] *= correction1;
        }
        for (int j = 0; j < key_count; j++)
        {
            const float p0 = __shfl_sync(0xffffffffu, probability0, j);
            const float p1 = __shfl_sync(0xffffffffu, probability1, j);
            #pragma unroll
            for (int i = 0; i < 8; i++)
            {
                const int o = lane + i * 32;
                if (o < p.out_embed_dim)
                {
                    const float v = tile[j * (p.out_embed_dim + 1) + o];
                    output_value0[i] = fmaf(p0, v, output_value0[i]);
                    output_value1[i] = fmaf(p1, v, output_value1[i]);
                }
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

static int sdpa_cuda_launch_tiled16_attention(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                              const CudaMat* attn_mask, CudaMat& output, float scale,
                                              int num_heads_per_group)
{
    if (value.w > 256)
        return 1;
    const int max_dim = query.w > value.w ? query.w : value.w;
    const size_t shared_bytes = ((size_t)32 * (max_dim + 1) + 16 * (query.w + 1)) * sizeof(float);
    if (shared_bytes > 48u * 1024u)
        return 1;

    SDPACudaParam p = {};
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
    auto kernel = query.w == 64 && value.w == 64 ? sdpa_tiled16_attention_kernel<64>
                : query.w == 128 && value.w == 128 ? sdpa_tiled16_attention_kernel<128>
                                                    : sdpa_tiled16_attention_kernel<0>;
    sdpa_algorithm = "tiled16_fp32";
    kernel<<<blocks, 256, shared_bytes, stream>>>(
        (const float*)query.gpu_data, (const float*)key.gpu_data, (const float*)value.gpu_data,
        attn_mask ? (const float*)attn_mask->gpu_data : 0, (float*)output.gpu_data, p);
    return sdpa_cuda_check_error();
}

static int sdpa_cuda_launch_tiled_attention(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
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

    SDPACudaParam p = {};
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

    sdpa_algorithm = "tiled_fp32";
    sdpa_tiled_attention_kernel<<<blocks, queries_per_block * 32, shared_bytes, stream>>>(
        (const float*)query.gpu_data, (const float*)key.gpu_data, (const float*)value.gpu_data,
        attn_mask ? (const float*)attn_mask->gpu_data : 0, (float*)output.gpu_data, p);
    return sdpa_cuda_check_error();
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

// A decode block shares its query across many keys. Split PV across
// eight warps so the output width does not limit parallelism.
template<typename Storage>
struct alignas(sizeof(Storage) * 4) SDPADecodePack
{
    Storage x[4];
};

struct SDPANoAppend
{
    static constexpr bool enabled = false;
};

struct SDPADecodeAppend
{
    static constexpr bool enabled = true;

    struct Tensor
    {
        const void* current;
        void* output;
        size_t current_step;
        size_t output_step;
    };

    Tensor key;
    Tensor value;
};

// For a growing cache, every CTA reads the original history and current
// token. Only the first set of query heads in the KV group copies its
// disjoint slice to the new cache. Copy the storage pack before conversion.
template<typename Pack>
__device__ __forceinline__ Pack sdpa_decode_append_pack(const Pack* history, SDPADecodeAppend::Tensor tensor,
                                                        int group, int start, int j, int col, int last, bool owner)
{
    const Pack* current = static_cast<const Pack*>(tensor.current) + (size_t)group * (tensor.current_step / 4);
    const Pack x = start + j == last ? current[col] : history[j * 32 + col];
    if (owner)
    {
        Pack* dst = static_cast<Pack*>(tensor.output) + (size_t)group * (tensor.output_step / 4);
        dst[(size_t)(start + j) * 32 + col] = x;
    }
    return x;
}

template<typename Storage, typename Mask, int Packs, int Heads = 1, typename Cache = SDPANoAppend>
__global__ void sdpa_decode_vector_kernel(const Storage* __restrict__ query,
                                          const Storage* __restrict__ key,
                                          const Storage* __restrict__ value,
                                          const Mask* __restrict__ attn_mask,
                                          float* __restrict__ workspace,
                                          Storage* __restrict__ output,
                                          SDPACudaParam p, int split_count, int row_offset, int keys_per_block, Cache cache)
{
    const int head = row_offset + blockIdx.y * Heads;
    const int kv_head = head / p.num_heads_per_group;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int start = blockIdx.x * keys_per_block;
    const int count = min(keys_per_block, p.dst_seqlen - start);
    typedef SDPADecodePack<Storage> Pack;
    const Pack* k = (const Pack*)(key + (size_t)kv_head * p.key_cstep + (size_t)start * p.embed_dim);
    const Pack* v = (const Pack*)(value + (size_t)kv_head * p.value_cstep + (size_t)start * p.out_embed_dim);
    const int qwidth = Cache::enabled ? 32 : p.embed_dim / 4;
    const int vwidth = Cache::enabled ? 32 : p.out_embed_dim / 4;
    const bool owner = head == kv_head * p.num_heads_per_group;
    __shared__ float maxima[Heads][8];
    __shared__ float sums[Heads][8];
    __shared__ SDPADecodePack<float> accum[Heads][8][32 * Packs];
    // Each warp consumes at most 32 keys. Keep one logit per lane and
    // broadcast it within that same warp for PV, including partial splits.
    // Independent subwarps cover several keys at once. A lane keeps
    // one logit from its own group for the later full-warp PV pass.
    constexpr int group_lanes = Heads == 4 || Packs == 2 ? 16 : 8;
    constexpr int groups = 32 / group_lanes;
    constexpr int query_packs = Packs * groups;
    const int sublane = lane % group_lanes;
    const int group = lane / group_lanes;
    const int slot = warp + (sublane * groups + group) * 8;
    float scores[Heads] = {};
    if (attn_mask && slot < count)
    {
        const size_t step = p.attn_mask_channels > 1 ? p.mask_cstep : 0;
        #pragma unroll
        for (int h = 0; h < Heads; h++)
            scores[h] = attn_mask[(head + h) * step + start + slot];
    }
    float qv[Heads][query_packs][4];
    float maximum[Heads];
    #pragma unroll
    for (int h = 0; h < Heads; h++)
    {
        const Pack* q = (const Pack*)(query + (size_t)(head + h) * p.query_cstep);
        #pragma unroll
        for (int i = 0; i < query_packs; i++)
        {
            const int col = i * group_lanes + sublane;
            const Pack x = col < qwidth ? q[col] : Pack{};
            #pragma unroll
            for (int t = 0; t < 4; t++)
                qv[h][i][t] = x.x[t];
        }
    }
    // Grouped queries use identical K/V rows. Keep their numerators
    // and normalization factors independent while sharing the loads.
    #pragma unroll 2
    for (int base = warp; base < count; base += groups * 8)
    {
        const int j = base + group * 8;
        float dot[Heads] = {};
        #pragma unroll
        for (int i = 0; i < query_packs; i++)
        {
            const int col = i * group_lanes + sublane;
            if (j < count && col < qwidth)
            {
                Pack x;
                if constexpr (Cache::enabled)
                    x = sdpa_decode_append_pack(k, cache.key, kv_head, start, j, col, p.dst_seqlen - 1, owner);
                else
                    x = k[j * qwidth + col];
                #pragma unroll
                for (int h = 0; h < Heads; h++)
                {
                    #pragma unroll
                    for (int t = 0; t < 4; t++)
                        dot[h] = fmaf(qv[h][i][t], x.x[t], dot[h]);
                }
            }
        }
        #pragma unroll
        for (int h = 0; h < Heads; h++)
        {
            #pragma unroll
            for (int offset = group_lanes / 2; offset; offset >>= 1)
                dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], offset, group_lanes);
            if (slot == j)
                scores[h] = dot[h] * p.scale + scores[h];
        }
    }
    #pragma unroll
    for (int h = 0; h < Heads; h++)
    {
        const float m = sdpa_cuda_warp_max(slot < count ? scores[h] : -FLT_MAX);
        if (lane == 0)
            maxima[h][warp] = m;
    }
    __syncthreads();
    #pragma unroll
    for (int h = 0; h < Heads; h++)
    {
        const float m = sdpa_cuda_warp_max(lane < 8 ? maxima[h][lane] : -FLT_MAX);
        maximum[h] = __shfl_sync(0xffffffffu, m, 0);
        scores[h] = slot < count ? __expf(scores[h] - maximum[h]) : 0.f;
        const float sum = sdpa_cuda_warp_sum(scores[h]);
        if (lane == 0)
            sums[h][warp] = sum;
    }

    #pragma unroll
    for (int i = 0; i < Packs; i++)
    {
        if (i * 32 >= vwidth)
            break;
        const int col = i * 32 + lane;
        float a[Heads][4] = {};
        #pragma unroll 4
        for (int j = warp; j < count; j += 8)
        {
            // Narrow heads can still own logits in lanes beyond vwidth.
            // Predicate the load only, so every lane reaches the shuffle.
            Pack x = {};
            if constexpr (Cache::enabled)
                x = sdpa_decode_append_pack(v, cache.value, kv_head, start, j, col, p.dst_seqlen - 1, owner);
            else if (col < vwidth)
                x = v[j * vwidth + col];
            #pragma unroll
            for (int h = 0; h < Heads; h++)
            {
                const int src = (j / 8) / groups + ((j / 8) % groups) * group_lanes;
                const float weight = __shfl_sync(0xffffffffu, scores[h], src);
                #pragma unroll
                for (int t = 0; t < 4; t++)
                    a[h][t] = fmaf(weight, x.x[t], a[h][t]);
            }
        }
        if (col < vwidth)
        {
            #pragma unroll
            for (int h = 0; h < Heads; h++)
            {
                #pragma unroll
                for (int t = 0; t < 4; t++)
                    accum[h][warp][col].x[t] = a[h][t];
            }
        }
    }
    __syncthreads();
    const int o = threadIdx.x;
    if (o >= p.out_embed_dim)
        return;
    #pragma unroll
    for (int h = 0; h < Heads; h++)
    {
        float a = 0.f;
        float denom = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; i++)
        {
            a += accum[h][i][o / 4].x[o % 4];
            denom += sums[h][i];
        }
        if (workspace)
        {
            float* partial = workspace + (((size_t)blockIdx.y * Heads + h) * split_count + blockIdx.x) * (p.out_embed_dim + 2u);
            if (o == 0)
            {
                partial[0] = maximum[h];
                partial[1] = denom;
            }
            partial[o + 2] = a;
        }
        else
            output[(size_t)(head + h) * p.output_cstep + o] = a / denom;
    }
}

template<typename Storage, typename Mask, bool Fixed = false>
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

    // Cache one query per warp for 512-wide decode and retain the original FMA order.
    float cached_query[Fixed ? 16 : 1];
    if (Fixed)
    {
        #pragma unroll
        for (int i = 0; i < 16; i++)
            cached_query[i] = qptr[i * 32 + lane];
    }
    constexpr int unroll_k = Fixed ? 4 : 1;
    float row_max = -FLT_MAX;
    #pragma unroll unroll_k
    for (int j = warp; j < key_count; j += 8)
    {
        const Storage* kptr = kptr_base + (size_t)j * p.embed_dim;
        float dot = 0.f;
        if (Fixed)
        {
            #pragma unroll
            for (int i = 0; i < 16; i++)
                dot = fmaf(cached_query[i], kptr[i * 32 + lane], dot);
        }
        else
        {
            for (int d = lane; d < p.embed_dim; d += 32)
                dot = fmaf(qptr[d], kptr[d], dot);
        }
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
        constexpr int unroll_v = Fixed ? 16 : 1;
        #pragma unroll unroll_v
        for (int j = 0; j < key_count; j++)
            acc = fmaf(scores[j], vptr_base[(size_t)j * (Fixed ? 512 : p.out_embed_dim) + o], acc);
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
    __shared__ float weights[32];
    if (p.src_seqlen == 1 && split_count <= 32)
    {
        // Share one normalization factor per split across all output channels.
        if (threadIdx.x < 32)
        {
            const int lane = threadIdx.x;
            const float m = lane < split_count ? partial[lane * stride] : -FLT_MAX;
            const float d = lane < split_count ? partial[lane * stride + 1] : 0.f;
            const float maximum = __shfl_sync(0xffffffffu, sdpa_cuda_warp_max(m), 0);
            const float scale = lane < split_count ? expf(m - maximum) : 0.f;
            weights[lane] = scale;
            const float sum = sdpa_cuda_warp_sum(scale * d);
            if (lane == 0)
                row_sum = sum;
        }
        __syncthreads();
        for (int o = threadIdx.x; o < p.out_embed_dim; o += blockDim.x)
        {
            float acc = 0.f;
            #pragma unroll 4
            for (int i = 0; i < split_count; i++)
                acc = fmaf(weights[i], partial[i * stride + o + 2], acc);
            result[o] = acc / row_sum;
        }
        return;
    }
    // The split metadata of a long context spans multiple warp loads.
    // Cooperatively reduce it before the output-channel pass.
    if (threadIdx.x < 32)
    {
        float maximum = -FLT_MAX;
        for (int i = threadIdx.x; i < split_count; i += 32)
            maximum = fmaxf(maximum, partial[i * stride]);
        maximum = __shfl_sync(0xffffffffu, sdpa_cuda_warp_max(maximum), 0);

        float sum = 0.f;
        for (int i = threadIdx.x; i < split_count; i += 32)
            sum += expf(partial[i * stride] - maximum) * partial[i * stride + 1];
        sum = sdpa_cuda_warp_sum(sum);
        if (threadIdx.x == 0)
        {
            row_max = maximum;
            row_sum = sum;
        }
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

static int sdpa_cuda_prepare_workspace(const SDPAWorkspace& scratch, size_t count)
{
    if (count > sdpa_workspace_limit / sizeof(float))
        return 1;

    CudaMat& workspace = scratch.buffer;
    if (!workspace.gpu_data || (size_t)workspace.w < count)
    {
        workspace.create((int)count, sizeof(float), scratch.allocator);
        if (!workspace.gpu_data)
        {
            // The tiled path can run without scratch. Preserve other asynchronous errors.
            const cudaError_t err = cudaGetLastError();
            if (err == cudaSuccess || err == cudaErrorMemoryAllocation)
                return 1;
            NCNN_LOGE("  *  CUDA SDPA forward failed  workspace allocation failed  %s", cudaGetErrorString(err));
            return -1;
        }
    }
    return 0;
}

template<typename Storage, typename Mask, typename Cache = SDPANoAppend>
static int sdpa_cuda_launch_split_attention(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                             const CudaMat* attn_mask, CudaMat& output, float scale,
                                             int num_heads_per_group, const SDPAWorkspace& workspace, Cache cache = {})
{
    const int rows = query.h * query.c;
    const int dst_seqlen = key.h + (Cache::enabled ? 1 : 0);
    const bool vector_decode = query.h == 1 && rows <= 65535 && query.w <= 256 && value.w <= 256
                               && ((query.w | value.w | query.cstep | key.cstep | value.cstep) & 3) == 0
                               && (((uintptr_t)query.gpu_data | (uintptr_t)key.gpu_data | (uintptr_t)value.gpu_data) % alignof(SDPADecodePack<Storage>)) == 0;
    // Split short reductions more finely when the head grid would leave
    // SMs idle. Keep single-block rows free of a separate merge launch.
    const bool split_short = vector_decode && dst_seqlen > decode_keys_per_block && (size_t)rows * dst_seqlen <= 32768 && dst_seqlen <= 4096;
    const int keys_per_block = split_short ? decode_keys_per_block / 2 : decode_keys_per_block;
    const int split_count = (dst_seqlen - 1) / keys_per_block + 1;
    if constexpr (Cache::enabled)
    {
        if (!vector_decode || split_short || (num_heads_per_group & 1) || (size_t)rows * split_count < 256)
            return 1;

        // Current tokens and cache destinations can be offset or pitched views.
        const size_t steps = cache.key.current_step | cache.key.output_step | cache.value.current_step | cache.value.output_step;
        const uintptr_t addresses = (uintptr_t)cache.key.current | (uintptr_t)cache.key.output | (uintptr_t)cache.value.current | (uintptr_t)cache.value.output;
        if ((steps & 3) != 0 || addresses % alignof(SDPADecodePack<Storage>) != 0)
            return 1;
    }
    int tile_rows = rows;
    float* partial = 0;
    if (split_count > 1)
    {
        const size_t per_row = (size_t)split_count * (value.w + 2u);
        const size_t max_rows = sdpa_workspace_limit / sizeof(float) / per_row;
        tile_rows = max_rows < (size_t)rows ? (int)max_rows : rows;
        if (tile_rows == 0 || (Cache::enabled && tile_rows != rows))
            return 1;
        const int workspace_ret = sdpa_cuda_prepare_workspace(workspace, tile_rows * per_row);
        if (workspace_ret != 0)
            return workspace_ret;
        partial = (float*)workspace.buffer.gpu_data;
    }

    SDPACudaParam p = {};
    p.src_seqlen = query.h;
    p.dst_seqlen = dst_seqlen;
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
        if (vector_decode)
        {
            const bool wide = query.w > 128 || value.w > 128;
            const bool paired = !wide && !split_short && (num_heads_per_group & 1) == 0 && ((first | count) & 1) == 0
                                && (size_t)count * split_count >= 256;
            // Four-way sharing reduces the KV reads again, but needs enough
            // independent splits to keep the smaller grid busy.
            const bool grouped = paired && ((num_heads_per_group | first | count) & 3) == 0
                                 && (size_t)count * split_count >= 1024;
            const dim3 blocks_per_grid(split_count, grouped ? count / 4 : paired ? count / 2 : count);
            auto kernel = grouped ? sdpa_decode_vector_kernel<Storage, Mask, 1, 4, Cache>
                                  : sdpa_decode_vector_kernel<Storage, Mask, 1, 2, Cache>;
            if constexpr (Cache::enabled)
                sdpa_algorithm = grouped ? "decode_append_gqa4" : "decode_append_gqa2";
            else
            {
                if (!paired)
                    kernel = wide ? sdpa_decode_vector_kernel<Storage, Mask, 2> : sdpa_decode_vector_kernel<Storage, Mask, 1>;
                sdpa_algorithm = grouped ? "decode_gqa4" : paired ? "decode_gqa2" : "decode_vector";
            }
            kernel<<<blocks_per_grid, 256, 0, stream>>>(
                (const Storage*)query.gpu_data, (const Storage*)key.gpu_data, (const Storage*)value.gpu_data,
                attn_mask ? (const Mask*)attn_mask->gpu_data : 0, partial, (Storage*)output.gpu_data, p, split_count, first, keys_per_block, cache);
        }
        else
        {
            const bool fixed = sizeof(Storage) == 2 && query.h == 1 && query.w == 512 && value.w == 512;
            auto kernel = fixed ? sdpa_decode_kernel<Storage, Mask, true> : sdpa_decode_kernel<Storage, Mask>;
            if (fixed)
                sdpa_algorithm = "decode_512";
            kernel<<<count * split_count, 256, 0, stream>>>(
                (const Storage*)query.gpu_data, (const Storage*)key.gpu_data, (const Storage*)value.gpu_data,
                attn_mask ? (const Mask*)attn_mask->gpu_data : 0, partial, (Storage*)output.gpu_data, p, split_count, first);
        }
        if (sdpa_cuda_check_error() != 0)
            return -1;
        if (partial)
        {
            sdpa_merge_decode_kernel<<<count, 128, 0, stream>>>(partial, (Storage*)output.gpu_data, p, split_count, first);
            if (sdpa_cuda_check_error() != 0)
                return -1;
        }
    }
    return 0;
}

template<typename Narrow>
static int sdpa_cuda_launch_storage(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value, const CudaMat* mask,
                                    CudaMat& output, float scale, int heads_per_group, const SDPAWorkspace& workspace)
{
    // QK and PV reductions, exponentials and normalization stay in FP32 for either
    // arithmetic setting. Even a single legal FP16 query/key product can exceed 65504.
    if (query.elemsize == 4u)
        return sdpa_cuda_launch_split_attention<float, Narrow>(stream, query, key, value, mask, output, scale, heads_per_group, workspace);
    if (mask && mask->elemsize == 4u)
        return sdpa_cuda_launch_split_attention<Narrow, float>(stream, query, key, value, mask, output, scale, heads_per_group, workspace);
    return sdpa_cuda_launch_split_attention<Narrow, Narrow>(stream, query, key, value, mask, output, scale, heads_per_group, workspace);
}

// Let one warp own the score row, avoiding two block reductions.
// Bound register use at 32 floats per lane, then switch to block reductions.
template<int values_per_thread, bool Full = false, bool Masked = false>
__global__ void sdpa_softmax_warp_kernel(float* __restrict__ scores, int rows, int dst_seqlen, float scale,
                                         const float* mask = 0, int mask_w = 0, size_t mask_cstep = 0, int query_rows = 1)
{
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows)
        return;

    const int lane = threadIdx.x & 31;
    if (Full)
        dst_seqlen = values_per_thread * 32;
    float* scoreptr = scores + (size_t)row * dst_seqlen;
    if constexpr (Masked)
        mask += (row / query_rows) * mask_cstep + (size_t)(row % query_rows) * mask_w;
    float values[values_per_thread];
    float maximum = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        const int column = lane + i * 32;
        values[i] = column < dst_seqlen ? scoreptr[column] * scale : -FLT_MAX;
        if constexpr (Masked)
            if (column < dst_seqlen)
                values[i] += mask[column];
        maximum = fmaxf(maximum, values[i]);
    }
    maximum = __shfl_sync(0xffffffffu, sdpa_cuda_warp_max(maximum), 0);

    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < values_per_thread; i++)
    {
        if (lane + i * 32 < dst_seqlen)
            values[i] = values_per_thread <= 4 ? expf(values[i] - maximum) : __expf(values[i] - maximum);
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

// Complete, aligned FP32 rows without a mask use vector transfers.
// A warp handles short rows and a block shares longer ones.
template<int Packs, int Warps = 1>
__global__ void sdpa_softmax_packed_kernel(float* __restrict__ scores, int rows, float scale)
{
    constexpr int threads = Warps * 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = Warps == 1 ? blockIdx.x * 4 + warp : blockIdx.x;
    if (row >= rows)
        return;

    const int column = Warps == 1 ? lane : threadIdx.x;
    float4* ptr = reinterpret_cast<float4*>(scores) + (size_t)row * threads * Packs + column;
    __shared__ float partials[2][Warps];
    float4 values[Packs];
    float local_max = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < Packs; i++)
    {
        const float4 x = ptr[i * threads];
        const float4 v = make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
        values[i] = v;
        local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
    float maximum = sdpa_cuda_warp_max(local_max);
    if constexpr (Warps == 1)
        maximum = __shfl_sync(0xffffffffu, maximum, 0);
    else
    {
        // Broadcast the few partials from shared memory. Separate arrays
        // for maxima and sums avoid an extra barrier before reusing storage.
        if (lane == 0)
            partials[0][warp] = maximum;
        __syncthreads();
        maximum = partials[0][0];
        #pragma unroll
        for (int i = 1; i < Warps; i++)
            maximum = fmaxf(maximum, partials[0][i]);
    }

    float local_sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Packs; i++)
    {
        float4 v = values[i];
        v.x = Packs == 1 ? expf(v.x - maximum) : __expf(v.x - maximum);
        v.y = Packs == 1 ? expf(v.y - maximum) : __expf(v.y - maximum);
        v.z = Packs == 1 ? expf(v.z - maximum) : __expf(v.z - maximum);
        v.w = Packs == 1 ? expf(v.w - maximum) : __expf(v.w - maximum);
        values[i] = v;
        local_sum += (v.x + v.y) + (v.z + v.w);
    }
    float sum = sdpa_cuda_warp_sum(local_sum);
    if constexpr (Warps == 1)
        sum = __shfl_sync(0xffffffffu, sum, 0);
    else
    {
        if (lane == 0)
            partials[1][warp] = sum;
        __syncthreads();
        sum = partials[1][0];
        #pragma unroll
        for (int i = 1; i < Warps; i++)
            sum += partials[1][i];
    }

    const float inv_sum = 1.f / sum;
    #pragma unroll
    for (int i = 0; i < Packs; i++)
    {
        const float4 v = values[i];
        ptr[i * threads] = make_float4(v.x * inv_sum, v.y * inv_sum, v.z * inv_sum, v.w * inv_sum);
    }
}

// Keep scores and exponentials in registers until the row is normalized.
template<int threads, int values_per_thread>
__global__ void sdpa_softmax_rows_kernel(float* __restrict__ scores, int cols, int stride, float scale)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float* row = scores + (size_t)blockIdx.x * stride;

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

static int sdpa_cuda_launch_attention(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                      const CudaMat* attn_mask, CudaMat& output, float scale,
                                      int num_heads_per_group)
{
    const int row_count = query.h * query.c;
    const int warps_per_block = 8;
    const int threads_per_block = warps_per_block * 32;
    const int blocks = (row_count + warps_per_block - 1) / warps_per_block;

    SDPACudaParam p = {};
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

    sdpa_algorithm = "warp_fp32";
    for (int out_start = 0; out_start < value.w; out_start += 256)
    {
        p.out_start = out_start;
        p.out_count = value.w - out_start < 256 ? value.w - out_start : 256;
        sdpa_attention_kernel<<<blocks, threads_per_block, 0, stream>>>(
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
    {
        // Long dense prefills use a single large product per tile. Keep the
        // full FP32 compute type for both score and value projections.
        if (n >= 2048 && (m >= 2048 || k >= 2048) && (m | n | k) % 16 == 0)
        {
            const cublasStatus_t status = cublasGemmEx(handle, trans_a, CUBLAS_OP_N, m, n, k, alpha,
                                                       a, CUDA_R_32F, lda, b, CUDA_R_32F, ldb, beta,
                                                       c, CUDA_R_32F, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            if (status != CUBLAS_STATUS_NOT_SUPPORTED && status != CUBLAS_STATUS_ARCH_MISMATCH)
                return status;
        }
        return cublasSgemm(handle, trans_a, CUBLAS_OP_N, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    }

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

// Subtracting the same vector from every key shifts each score row by
// a constant. Softmax cancels it, and outlier channels use less INT8 range.
template<typename Storage>
static __global__ void sdpa_key_mean_kernel(const Storage* key, size_t cstep, int rows, float* mean,
                                           const int* sharp_rows, int budget, int* refine, int tiles)
{
    if (*sharp_rows > budget)
    {
        if (threadIdx.x == 0 && blockIdx.x == 0)
            refine[blockIdx.y * (tiles + 1) + tiles] = 1;
        return;
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col = blockIdx.x * 32 + lane;
    key += blockIdx.y * cstep + col;
    // Scale by a power of two before summation to keep large BF16 keys in range.
    const float prescale = ldexpf(1.f, __clz(rows) - 32);
    float sum = 0.f;
    for (int r = warp; r < rows; r += 8)
        sum += (float)key[r * 128] * prescale;

    __shared__ float partial[8][32];
    partial[warp][lane] = sum;
    __syncthreads();
    if (warp == 0)
    {
        #pragma unroll
        for (int i = 1; i < 8; i++)
            sum += partial[i][lane];
        mean[blockIdx.y * 128 + col] = sum / (rows * prescale);
    }
}

// One warp quantizes a 128-element Q or K row. Keep scales in FP32.
template<typename Storage>
static __global__ void sdpa_quantize_qk_kernel(const Storage* query, const Storage* key, const float* mean,
                                               size_t query_cstep, size_t key_cstep, int rows, int tiles,
                                               unsigned int* packed, float* scales, int* refine, const int* sharp_rows, int budget)
{
    if (*sharp_rows > budget)
        return;

    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= rows)
        return;
    const int head = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const bool is_key = blockIdx.z != 0;
    const Storage* src = is_key ? key + head * key_cstep : query + head * query_cstep;
    const int index = (blockIdx.z * gridDim.y + head) * rows + row;
    float x[4];
    float amax = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const int d = lane * 4 + i;
        x[i] = (float)src[row * 128 + d] - (is_key ? mean[head * 128 + d] : 0.f);
        amax = fmaxf(amax, fabsf(x[i]));
    }
    amax = __shfl_sync(0xffffffffu, sdpa_cuda_warp_max(amax), 0);
    const float step = amax * (1.f / 127.f);
    if (lane == 0)
        scales[index] = step;
    const float multiplier = amax > 0.f ? 127.f / amax : 0.f;
    unsigned int bits = 0;
    float norm = 0.f;
    float error = 0.f;
    float erased = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const float scaled = x[i] * multiplier;
        const int q = __float2int_rn(scaled);
        bits |= (q & 255u) << (8 * i);
        const float diff = scaled - q;
        norm += scaled * scaled;
        error += diff * diff;
        if (q == 0)
            erased += fabsf(scaled);
    }
    packed[index * 32 + lane] = bits;

    // Check both relative error and the absolute mass rounded to zero.
    // Coherent small components can dominate QK even in a high-norm row.
    // A lossy K row affects every query in its head.
    const float excess = sdpa_cuda_warp_sum(error * (64.f * 64.f) - norm);
    const float lost = sdpa_cuda_warp_sum(erased);
    if (lane == 0 && (excess > 0.f || lost > 8.f))
        atomicExch(refine + head * (tiles + 1) + (is_key ? tiles : row / 64), 1);
}

// One block shares a K/V tile across four warps of 16 query rows.
// No attention scores or partial results are written to global memory.
#if __CUDA_ARCH__ >= 800
template<int Dim>
static __device__ __forceinline__ unsigned int sdpa_flash_address(uint4* tile, int row, int vector)
{
    // A 96-wide row contains twelve vectors. Swizzle within groups of
    // four so the last group stays inside its row.
    const int swizzle = Dim == 96 ? (row >> 1) & 3 : row & 7;
    return (unsigned int)__cvta_generic_to_shared(tile + row * (Dim / 8) + (vector ^ swizzle));
}

template<int Dim, int Columns, int Threads>
static __device__ __forceinline__ void sdpa_flash_copy(uint4* tile, const unsigned short* src, int length, int width)
{
    // A complete, unpadded tile needs neither per-vector bounds checks
    // nor zero-fill predicates. Partial and strided tiles keep the guarded path.
    if (length >= Columns && width == Dim)
    {
        #pragma unroll
        for (int i = 0; i < Columns * (Dim / 8); i += Threads)
        {
            const int index = i + threadIdx.x;
            const unsigned int dst = sdpa_flash_address<Dim>(tile, index / (Dim / 8), index % (Dim / 8));
            const uint4* ptr = reinterpret_cast<const uint4*>(src) + index;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(dst), "l"(ptr) : "memory");
        }
        asm volatile("cp.async.commit_group;" : : : "memory");
        return;
    }

    #pragma unroll
    for (int i = 0; i < Columns * (Dim / 8); i += Threads)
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

// Estimate the fraction of 64-row tiles that would need to run twice.
// Sample 16 rows per head, including both ends, against every key. A warp
// produces a stable partial softmax for 32 keys without reading V.
template<bool BF16>
static __global__ void sdpa_probe_scores_kernel(const unsigned short* query, const unsigned short* key,
                                                 size_t query_cstep, size_t key_cstep, int rows, float scale, float2* partial)
{
#if __CUDA_ARCH__ >= 800
    const int head = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int pair = lane & 3;
    const int chunk = blockIdx.x * 4 + threadIdx.x / 32;
    const int chunks = (rows + 31) / 32;
    if (chunk >= chunks)
        return;

    const unsigned int* q = reinterpret_cast<const unsigned int*>(query + head * query_cstep);
    const unsigned int* k = reinterpret_cast<const unsigned int*>(key + head * key_cstep);
    const int row0 = (lane / 4) * (rows - 1) / 15;
    const int row1 = (lane / 4 + 8) * (rows - 1) / 15;
    float scores[4][4] = {};
    #pragma unroll
    for (int d = 0; d < 64; d += 8)
    {
        const int idx = d + pair;
        const unsigned int qa[4] = {q[row0 * 64 + idx], q[row1 * 64 + idx],
                                    q[row0 * 64 + idx + 4], q[row1 * 64 + idx + 4]};
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const int base = min(chunk * 32 + j * 8 + lane / 4, rows - 1) * 64 + idx;
            sdpa_flash_mma<BF16>(scores[j], qa, k[base], k[base + 4]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; r++)
    {
        float m = -FLT_MAX;
        #pragma unroll
        for (int j = 0; j < 4; j++)
        {
            #pragma unroll
            for (int t = 0; t < 2; t++)
            {
                float& x = scores[j][2 * r + t];
                x = chunk * 32 + j * 8 + 2 * pair + t < rows ? x * scale : -INFINITY;
                m = fmaxf(m, x);
            }
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        float sum = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++)
            sum += __expf(scores[j][2 * r] - m) + __expf(scores[j][2 * r + 1] - m);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if (pair == 0)
            partial[(head * 16 + lane / 4 + r * 8) * chunks + chunk] = make_float2(m, sum);
    }
#endif
}

// Keep the decision on the submission stream. The same geometry can have
// very different attention distributions in successive transformer layers.
template<bool BF16>
static __global__ void sdpa_tune_kernel(const float2* partial, int chunks, int* sharp_rows)
{
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    partial += row * chunks;
    float m = -FLT_MAX;
    for (int i = lane; i < chunks; i += 32)
        m = fmaxf(m, partial[i].x);
    m = __shfl_sync(0xffffffffu, sdpa_cuda_warp_max(m), 0);
    float sum = 0.f;
    for (int i = lane; i < chunks; i += 32)
        sum += partial[i].y * __expf(partial[i].x - m);
    sum = sdpa_cuda_warp_sum(sum);
    if (lane == 0 && sum < (BF16 ? 32.f : 64.f))
        atomicAdd(sharp_rows, 1);
}

// A pilot can miss an isolated group of sharp rows. Stop trying INT8 on
// later head slices if the measured rework exceeds the break-even budget.
template<bool BF16>
static __global__ void sdpa_update_plan_kernel(const int* refine, int tiles, int heads, int* sharp_rows)
{
    int tried = 0;
    int repeated = 0;
    for (int h = 0; h < heads; h++, refine += tiles + 1)
    {
        if (refine[tiles])
            continue;
        for (int i = threadIdx.x; i < tiles; i += 32)
        {
            tried += refine[i] != 1;
            repeated += refine[i] == 2;
        }
    }
    tried = (int)sdpa_cuda_warp_sum((float)tried);
    repeated = (int)sdpa_cuda_warp_sum((float)repeated);
    if (threadIdx.x == 0 && repeated * (BF16 ? 5 : 3) > tried)
        *sharp_rows = INT_MAX;
}

template<int Dim, bool BF16, bool Padded, bool Int8 = false, int Threads = 128, bool Masked = false, int QKDim = Dim>
static __global__ void sdpa_flash_kernel(const unsigned short* __restrict__ query, const unsigned short* __restrict__ key,
                                          const unsigned short* __restrict__ value, unsigned short* __restrict__ output,
                                          SDPACudaParam p, const float* scales, int* refine)
{
#if __CUDA_ARCH__ >= 800
    const int tile = blockIdx.y * (gridDim.x + 1) + blockIdx.x;
    if (refine)
    {
        const bool needs_flash = refine[tile] || refine[blockIdx.y * (gridDim.x + 1) + gridDim.x];
        if (Int8 == needs_flash)
            return;
    }

    // QK can reduce a wider head than the V tile and the output accumulators.
    // Packed INT8 Q/K use two values per 16-bit word in the same ldmatrix layout.
    const int Words = Int8 ? QKDim / 2 : QKDim;
    // Four warps sharing narrow K/V rows can amortize the online
    // normalization and tile barriers over twice as many keys.
    const int Columns = Int8 || (Threads == 128 && Dim == 64 && !Masked) ? 64 : 32;
    __shared__ uint4 ktile[Columns * (Words / 8)];
    __shared__ uint4 vtile[Columns * (Dim / 8)];
    const int head = blockIdx.y;
    const int kv_head = head / p.num_heads_per_group;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * (Threads / 2) + (threadIdx.x / 32) * 16 + lane / 4;
    const int pair = lane & 3;
    // Only the shared tiles and fragments are padded. Global strides stay native.
    const int qk_width = Padded ? p.embed_dim : Words;
    // Split only V and the output into 128-column slices. QK uses the full head width.
    const int v_offset = QKDim >= 256 ? blockIdx.z * Dim : 0;
    const int v_width = Padded || QKDim >= 256 ? p.out_embed_dim : Dim;
    const unsigned short* q = query + (size_t)head * p.query_cstep;
    const unsigned short* k = key + (size_t)kv_head * p.key_cstep;
    const unsigned short* v = value + (size_t)kv_head * p.value_cstep + v_offset;
    const float* key_scales = Int8 ? scales + (gridDim.y + head) * p.dst_seqlen : 0;
    unsigned int qa[Words / 16][4];
    float qscale[2];
    #pragma unroll
    for (int r = 0; r < 2; r++)
    {
        const int index = min(row + r * 8, p.src_seqlen - 1);
        if (Int8)
            qscale[r] = scales[head * p.src_seqlen + index] * p.scale;
        const unsigned int* qr = reinterpret_cast<const unsigned int*>(q + (size_t)index * qk_width);
        #pragma unroll
        for (int d = 0; d < Words / 16; d++)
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
    int begin = 0;
    int end = p.dst_seqlen;
    if constexpr (Masked && QKDim >= 256)
    {
        if (p.mask_ranges)
        {
            // Each warp computes the union across all row pairs in this block.
            // Keep the full range when the entire block is masked.
            const int pair_index = blockIdx.x * (Threads / 4) + lane;
            const int2 b = lane < Threads / 4 && pair_index <= (p.src_seqlen - 1) / 2
                         ? p.mask_ranges[pair_index] : make_int2(p.dst_seqlen, 0);
            const int lo = __reduce_min_sync(0xffffffffu, b.x);
            const int hi = __reduce_max_sync(0xffffffffu, b.y);
            if (lo < hi)
            {
                begin = lo;
                end = hi;
            }
        }
    }
    sdpa_flash_copy<Words, Columns, Threads>(ktile, k + (size_t)begin * qk_width, end - begin, qk_width);
    for (int start = begin; start < end; start += Columns)
    {
        const int length = end - start;
        asm volatile("cp.async.wait_group 0;" : : : "memory");
        __syncthreads();
        sdpa_flash_copy<Dim, Columns, Threads>(vtile, v + (size_t)start * v_width, length, v_width);
        float scores[Columns / 8][4] = {};
        int dots[Columns / 8][4] = {};
        #pragma unroll
        for (int d = 0; d < Words / 16; d++)
        {
            #pragma unroll
            for (int j = 0; j < Columns / 8; j += 2)
            {
                // Each half warp supplies the addresses of one 8 x 16 key fragment.
                const int kr = j * 8 + (lane & 7) + (lane / 16) * 8;
                const unsigned int addr = sdpa_flash_address<Words>(ktile, kr, d * 2 + ((lane >> 3) & 1));
                unsigned int b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr) : "memory");
                #pragma unroll
                for (int t = 0; t < 2; t++)
                {
                    if (Int8)
                    {
                        int* dst = dots[j + t];
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                     : "+r"(dst[0]), "+r"(dst[1]), "+r"(dst[2]), "+r"(dst[3])
                                     : "r"(qa[d][0]), "r"(qa[d][1]), "r"(qa[d][2]), "r"(qa[d][3]), "r"(b[2 * t]), "r"(b[2 * t + 1]));
                    }
                    else
                        sdpa_flash_mma<BF16>(scores[j + t], qa[d], b[2 * t], b[2 * t + 1]);
                }
            }
        }

        asm volatile("cp.async.wait_group 0;" : : : "memory");
        __syncthreads();
        if (length > Columns)
            sdpa_flash_copy<Words, Columns, Threads>(ktile, k + (size_t)(start + Columns) * qk_width, length - Columns, qk_width);

        // Four lanes hold a row of eight scores for each MMA fragment.
        // Rescale the previous numerator and denominator to the new maximum.
        #pragma unroll
        for (int r = 0; r < 2; r++)
        {
            float m = maximum[r];
            #pragma unroll
            for (int j = 0; j < Columns / 8; j++)
            {
                #pragma unroll
                for (int t = 0; t < 2; t++)
                {
                    float& score = scores[j][2 * r + t];
                    const int col = j * 8 + 2 * pair + t;
                    if (Int8)
                        score = col < length ? dots[j][2 * r + t] * qscale[r] * key_scales[start + col] : -INFINITY;
                    else
                        score = col < length ? score * p.scale : -INFINITY;
                    if constexpr (Masked)
                    {
                        const int qr = row + r * 8;
                        if (qr < p.src_seqlen && col < length)
                        {
                            const size_t index = head * p.mask_cstep + (size_t)qr * p.mask_w + start + col;
                            if (p.mask_fp32)
                                score += static_cast<const float*>(p.flash_mask)[index];
                            else
                            {
                                const unsigned short bits = static_cast<const unsigned short*>(p.flash_mask)[index];
                                score += BF16 ? (float)SDPABFloat{bits} : __half2float(__ushort_as_half(bits));
                            }
                        }
                    }
                    m = fmaxf(m, score);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
            const float correction = __expf(maximum[r] - m);
            maximum[r] = m;
            float partial = 0.f;
            #pragma unroll
            for (int j = 0; j < Columns / 8; j++)
            {
                #pragma unroll
                for (int t = 0; t < 2; t++)
                {
                    float& score = scores[j][2 * r + t];
                    score = __expf(score - m);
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
        for (int j = 0; j < Columns / 16; j++)
        {
            unsigned int hi[4], lo[4];
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const float* x = scores[2 * j + i / 2] + (i & 1) * 2;
                sdpa_flash_probability<BF16>(x[0], x[1], probability_scale, hi[i], lo[i]);
            }
            #pragma unroll
            for (int d = 0; d < Dim / 8; d += 2)
            {
                const unsigned int addr = sdpa_flash_address<Dim>(vtile, j * 16 + (lane & 15), d + lane / 16);
                unsigned int b[4];
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                             : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(addr) : "memory");
                #pragma unroll
                for (int t = 0; t < 2; t++)
                {
                    sdpa_flash_mma<BF16>(acc[d + t], hi, b[2 * t], b[2 * t + 1]);
                    if (!Int8 || BF16)
                        sdpa_flash_mma<BF16>(acc[d + t], lo, b[2 * t], b[2 * t + 1]);
                }
            }
        }
    }

    bool sharp = false;
    #pragma unroll
    for (int r = 0; r < 2; r++)
    {
        float sum = denominator[r];
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        if (row + r * 8 >= p.src_seqlen)
            continue;
        // The largest probability is 1/sum. A concentrated distribution
        // amplifies quantization error; refine its tile with the original Q/K.
        if (Int8 && sum < (BF16 ? 32.f : 64.f))
            sharp = true;
        const float norm = 1.f / (sum * probability_scale);
        unsigned short* dst = output + (size_t)head * p.output_cstep + (size_t)(row + r * 8) * v_width + v_offset;
        #pragma unroll
        for (int d = 0; d < Dim / 8; d++)
        {
            if (d * 8 >= v_width)
                continue;
            // Each lane owns an aligned pair. Retain NCNN's BF16 tie handling.
            const float x = acc[d][r * 2] * norm;
            const float y = acc[d][r * 2 + 1] * norm;
            unsigned int packed;
            if constexpr (BF16)
            {
                SDPABFloat a, b;
                a = x;
                b = y;
                packed = (unsigned int)a.bits | ((unsigned int)b.bits << 16);
            }
            else
                packed = sdpa_flash_pair<false>(x, y);
            reinterpret_cast<unsigned int*>(dst)[d * 4 + pair] = packed;
        }
    }
    if (Int8)
    {
        const int any_sharp = __syncthreads_or(sharp);
        if (threadIdx.x == 0)
            refine[tile] = any_sharp ? 2 : 0; // 1 is prefiltered, 2 is a measured retry.
    }
#endif // __CUDA_ARCH__ >= 800
}

template<int Dim, bool BF16, bool Padded, bool Int8, int QKDim = Dim>
static int sdpa_flash_capability()
{
    int device;
    cudaError_t err = cudaGetDevice(&device);
    static thread_local int last_device = -1;
    static thread_local bool available = false;
    if (err == cudaSuccess && device != last_device)
    {
        // A newer GPU may still be using a pre-Ampere PTX image.
        cudaFuncAttributes attr;
        err = cudaFuncGetAttributes(&attr, sdpa_flash_kernel<Dim, BF16, Padded, Int8, 128, false, QKDim>);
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
    return available ? 0 : 1;
}

// Record the outermost 32-key tiles visible to either row of each pair.
// Only exact negative infinity may hide a key. Preserve finite biases and interior gaps.
template<typename Bits, Bits Hidden>
__global__ void sdpa_mask_ranges_kernel(const Bits* __restrict__ mask, int width, int rows, int stride, int2* __restrict__ ranges)
{
    const int pair = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int row = pair * 2;
    const int lane = threadIdx.x & 31;
    if (row >= rows)
        return;

    const Bits* ptr = mask + (size_t)row * stride;
    int first = width;
    int end = 0;
    for (int base = 0; base < width; base += 32)
    {
        const int x = base + lane;
        const bool live = x < width && (ptr[x] != Hidden || (row + 1 < rows && ptr[(size_t)stride + x] != Hidden));
        if (__any_sync(0xffffffffu, live))
        {
            first = min(first, base);
            end = base + 32;
        }
    }
    if (!lane)
        ranges[pair] = make_int2(first, min(end, width));
}

template<int Dim, bool BF16, bool Padded = false, int QKDim = Dim>
static int sdpa_cuda_launch_flash(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                  CudaMat& output, float scale, int heads_per_group, const CudaMat* mask = 0,
                                  const SDPAWorkspace* workspace = 0)
{
    const int ret = sdpa_flash_capability<Dim, BF16, Padded, false, QKDim>();
    if (ret != 0)
        return ret;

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
    if (mask)
    {
        p.flash_mask = mask->gpu_data;
        p.mask_fp32 = mask->elemsize == 4u;
        p.mask_cstep = mask->c > 1 ? mask->cstep : 0;
        p.mask_w = mask->w;
        if constexpr (QKDim >= 256)
        {
            if (workspace && mask->c == 1 && query.h >= 128 && key.h >= 256)
            {
                const int pairs = (query.h - 1) / 2 + 1;
                const int status = sdpa_cuda_prepare_workspace(*workspace, 2u * pairs);
                if (status < 0)
                    return status;
                if (status == 0)
                {
                    int2* ranges = static_cast<int2*>(workspace->buffer.gpu_data);
                    const int threads_per_block = 128;
                    const int blocks_per_grid = (pairs + 3) / 4;
                    if (p.mask_fp32)
                        sdpa_mask_ranges_kernel<unsigned int, 0xff800000u><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                            static_cast<const unsigned int*>(p.flash_mask), key.h, query.h, mask->w, ranges);
                    else
                        sdpa_mask_ranges_kernel<unsigned short, BF16 ? 0xff80 : 0xfc00><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                            static_cast<const unsigned short*>(p.flash_mask), key.h, query.h, mask->w, ranges);
                    if (sdpa_cuda_check_error() != 0)
                        return -1;
                    p.mask_ranges = ranges;
                }
            }
        }
    }

    // Smaller tiles expose more independent blocks for short prefills.
    const size_t rows = (size_t)query.h * query.c;
    const bool small = query.h < 64 || rows < 2048 || (mask && rows < 8192);
    const bool medium = Dim == 128 && !Padded && rows < 8192;
    // A 32-row K tile has 1024 vectors at D=256 and 2048 at D=512.
    // Limit each lane to 16 asynchronous copies per group.
    constexpr int small_threads = QKDim >= 512 ? 128 : QKDim > 128 ? 64 : 32;
    const int threads_per_block = small ? small_threads : medium && QKDim < 512 ? 64 : 128;
    const dim3 blocks_per_grid((query.h - 1) / (threads_per_block / 2) + 1, query.c, QKDim >= 256 ? value.w / Dim : 1);
    auto kernel = small ? sdpa_flash_kernel<Dim, BF16, Padded, false, small_threads, false, QKDim>
                        : sdpa_flash_kernel<Dim, BF16, Padded, false, 128, false, QKDim>;
    if constexpr (Dim == 128 && !Padded && QKDim < 512)
    {
        if (threads_per_block == 64)
            kernel = sdpa_flash_kernel<Dim, BF16, Padded, false, 64, false, QKDim>;
    }
    if constexpr (!Padded)
    {
        if (mask)
            kernel = small ? sdpa_flash_kernel<Dim, BF16, false, false, small_threads, true, QKDim>
                           : sdpa_flash_kernel<Dim, BF16, false, false, 128, true, QKDim>;
    }
    kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const unsigned short*>(query.gpu_data), static_cast<const unsigned short*>(key.gpu_data),
        static_cast<const unsigned short*>(value.gpu_data), static_cast<unsigned short*>(output.gpu_data), p, 0, 0);
    sdpa_algorithm = mask ? "flash_mask" : "flash";
    return sdpa_cuda_check_error();
}

template<typename Storage, bool BF16>
static int sdpa_cuda_launch_int8(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                 CudaMat& output, float scale, const SDPAWorkspace& workspace)
{
    const int ret = sdpa_flash_capability<128, BF16, false, true>();
    if (ret != 0)
        return ret;

    // Reuse a bounded head slice on the same stream. No L x L allocation.
    const int rows = query.h;
    const int tiles = (rows - 1) / 64 + 1;
    // Each head keeps a flag per query tile and one for the entire head.
    // Only the pilot and packed Q/K need to share temporary storage.
    const size_t words_per_head = 128 + (size_t)rows * 2 * (32 + 1);
    const size_t header = 4 + ((size_t)query.c * (tiles + 1) + 3) / 4 * 4;
    const size_t limit = sdpa_workspace_limit / sizeof(float);
    if (header >= limit)
        return 1;
    const int capacity = (int)((limit - header) / words_per_head);
    const int batch = std::min(query.c, capacity);
    const int chunks = (rows - 1) / 32 + 1;
    const size_t probe_words = (size_t)query.c * 16 * chunks * 2;
    if (!batch)
        return 1;
    const int workspace_ret = sdpa_cuda_prepare_workspace(workspace, header + std::max(probe_words, words_per_head * batch));
    if (workspace_ret != 0)
        return workspace_ret;

    int* sharp_rows = static_cast<int*>(workspace.buffer.gpu_data);
    int* flags = sharp_rows + 4;
    float2* partial = reinterpret_cast<float2*>(sharp_rows + header);
    const cudaError_t reset = cudaMemsetAsync(sharp_rows, 0, header * sizeof(int), stream);
    if (reset != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  reset attention tuning  %s", cudaGetErrorString(reset));
        return -1;
    }

    sdpa_probe_scores_kernel<BF16><<<dim3((chunks + 3) / 4, query.c), 128, 0, stream>>>(
        static_cast<const unsigned short*>(query.gpu_data), static_cast<const unsigned short*>(key.gpu_data),
        query.cstep, key.cstep, rows, scale, partial);
    if (sdpa_cuda_check_error() != 0)
        return -1;
    sdpa_tune_kernel<BF16><<<query.c * 4, 128, 0, stream>>>(partial, chunks, sharp_rows);
    if (sdpa_cuda_check_error() != 0)
        return -1;

    // One sharp row can invalidate 64 queries. Budget at most 1/8 of the
    // tiles for BF16 (two PV passes), 1/4 for FP16, including setup margin.
    const int budget = query.c * 16 / (64 * (BF16 ? 8 : 4));

    SDPACudaParam p = {};
    p.src_seqlen = rows;
    p.dst_seqlen = rows;
    p.embed_dim = p.out_embed_dim = 128;
    p.num_heads_per_group = 1;
    p.query_cstep = p.key_cstep = (size_t)rows * 64;
    p.value_cstep = value.cstep;
    p.output_cstep = output.cstep;
    p.scale = scale;
    SDPACudaParam fp = p;
    fp.query_cstep = query.cstep;
    fp.key_cstep = key.cstep;
    float* mean = reinterpret_cast<float*>(partial);
    unsigned int* packed = reinterpret_cast<unsigned int*>(mean + batch * 128);
    // Get feedback after about 512 query tiles, even if the workspace
    // could hold every head. This limits early retries if sampling missed peaks.
    const int first_batch = std::min(batch, (512 + tiles - 1) / tiles);
    for (int base = 0; base < query.c;)
    {
        const int heads = base == 0 ? first_batch : std::min(batch, query.c - base);
        const Storage* q = static_cast<const Storage*>(query.gpu_data) + base * query.cstep;
        const Storage* k = static_cast<const Storage*>(key.gpu_data) + base * key.cstep;
        const unsigned short* v = static_cast<const unsigned short*>(value.gpu_data) + base * value.cstep;
        unsigned short* out = static_cast<unsigned short*>(output.gpu_data) + base * output.cstep;
        float* scales = reinterpret_cast<float*>(packed + 2 * heads * rows * 32);
        int* refine = flags + base * (tiles + 1);
        sdpa_key_mean_kernel<<<dim3(4, heads), 256, 0, stream>>>(
            k, key.cstep, rows, mean, sharp_rows, budget, refine, tiles);
        if (sdpa_cuda_check_error() != 0)
            return -1;
        sdpa_quantize_qk_kernel<<<dim3((rows + 7) / 8, heads, 2), 256, 0, stream>>>(
            q, k, mean, query.cstep, key.cstep, rows, tiles, packed, scales, refine, sharp_rows, budget);
        if (sdpa_cuda_check_error() != 0)
            return -1;

        const unsigned short* q8 = reinterpret_cast<const unsigned short*>(packed);
        const unsigned short* k8 = q8 + heads * p.query_cstep;
        const dim3 blocks_per_grid(tiles, heads);
        sdpa_flash_kernel<128, BF16, false, true><<<blocks_per_grid, 128, 0, stream>>>(q8, k8, v, out, p, scales, refine);
        if (sdpa_cuda_check_error() != 0)
            return -1;
        base += heads;
        if (base < query.c)
        {
            sdpa_update_plan_kernel<BF16><<<1, 32, 0, stream>>>(refine, tiles, heads, sharp_rows);
            if (sdpa_cuda_check_error() != 0)
                return -1;
        }
    }

    // A single grid covers skipped and rejected tiles from all slices. Never
    // recompute a tile whose INT8 result passed both accuracy guards.
    sdpa_flash_kernel<128, BF16, false><<<dim3(tiles, query.c), 128, 0, stream>>>(
        static_cast<const unsigned short*>(query.gpu_data), static_cast<const unsigned short*>(key.gpu_data),
        static_cast<const unsigned short*>(value.gpu_data), static_cast<unsigned short*>(output.gpu_data), fp, 0, flags);
    sdpa_algorithm = "adaptive";
    return sdpa_cuda_check_error();
}

// Several queries of a single head reuse each vector loaded from K/V.
// One warp normalizes each row, then all warps cooperate on the PV sum.
// Keep scores in shared memory to avoid two short GEMMs and a score buffer.
template<int Width, int Rows, int MaxLength>
static __global__ void sdpa_short_fp32_kernel(const float4* query, const float4* key, const float4* value,
                                              const float* mask, float4* output, SDPACudaParam p)
{
    constexpr int packs = Width / 4;
    constexpr int threads = 32 * Rows;
    constexpr int stripes = threads / packs;
    const int tid = threadIdx.x;
    const int head = blockIdx.y;
    const int group = head / p.num_heads_per_group;
    const int first = blockIdx.x * Rows;
    const int lane = tid & 31;
    const int warp = tid / 32;
    const int sublane = tid & 15;
    const int length = p.dst_seqlen;
    const int queries = min(Rows, p.src_seqlen - first);
    __shared__ float scores[Rows][MaxLength];
    __shared__ float4 partial[Rows][threads];

    query += head * (p.query_cstep / 4) + (size_t)first * packs;
    key += group * (p.key_cstep / 4);
    value += group * (p.value_cstep / 4);
    if (mask)
        mask += head * p.mask_cstep + (size_t)first * p.mask_w;
    float4 q[Rows][packs / 16];
    #pragma unroll
    for (int r = 0; r < Rows; r++)
    {
        #pragma unroll
        for (int i = 0; i < packs / 16; i++)
            q[r][i] = query[min(r, queries - 1) * packs + i * 16 + sublane];
    }
    for (int base = 0; base < length; base += threads / 16)
    {
        const int col = base + tid / 16;
        float dot[Rows] = {};
        #pragma unroll
        for (int i = 0; i < packs / 16; i++)
        {
            const float4 k = key[min(col, length - 1) * packs + i * 16 + sublane];
            #pragma unroll
            for (int r = 0; r < Rows; r++)
            {
                dot[r] = fmaf(q[r][i].x, k.x, dot[r]);
                dot[r] = fmaf(q[r][i].y, k.y, dot[r]);
                dot[r] = fmaf(q[r][i].z, k.z, dot[r]);
                dot[r] = fmaf(q[r][i].w, k.w, dot[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; r++)
        {
            #pragma unroll
            for (int step = 8; step; step >>= 1)
                dot[r] += __shfl_down_sync(0xffffffffu, dot[r], step, 16);
            if (sublane == 0 && col < length)
                scores[r][col] = dot[r] * p.scale;
        }
    }
    __syncthreads();

    float prob[MaxLength / 32];
    float maximum = -FLT_MAX;
    #pragma unroll
    for (int j = 0; j < MaxLength / 32; j++)
    {
        const int col = j * 32 + lane;
        const float bias = mask && warp < queries && col < length ? mask[(size_t)warp * p.mask_w + col] : 0.f;
        prob[j] = col < length ? scores[warp][col] + bias : -FLT_MAX;
        maximum = fmaxf(maximum, prob[j]);
    }
    maximum = __shfl_sync(0xffffffffu, sdpa_cuda_warp_max(maximum), 0);
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < MaxLength / 32; j++)
    {
        prob[j] = j * 32 + lane < length ? __expf(prob[j] - maximum) : 0.f;
        sum += prob[j];
    }
    const float inv = 1.f / __shfl_sync(0xffffffffu, sdpa_cuda_warp_sum(sum), 0);
    #pragma unroll
    for (int j = 0; j < MaxLength / 32; j++)
        scores[warp][j * 32 + lane] = prob[j] * inv;
    __syncthreads();

    const int channel = tid % packs;
    float4 accum[Rows] = {};
    #pragma unroll 4
    for (int col = tid / packs; col < length; col += stripes)
    {
        const float4 v = value[col * packs + channel];
        #pragma unroll
        for (int r = 0; r < Rows; r++)
        {
            const float weight = scores[r][col];
            accum[r].x = fmaf(weight, v.x, accum[r].x);
            accum[r].y = fmaf(weight, v.y, accum[r].y);
            accum[r].z = fmaf(weight, v.z, accum[r].z);
            accum[r].w = fmaf(weight, v.w, accum[r].w);
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; r++)
        partial[r][tid] = accum[r];
    __syncthreads();
    const int row = tid / packs;
    if (row < queries)
    {
        float4 total = partial[row][channel];
        #pragma unroll
        for (int i = 1; i < stripes; i++)
        {
            const float4 x = partial[row][i * packs + channel];
            total.x += x.x;
            total.y += x.y;
            total.z += x.z;
            total.w += x.w;
        }
        output[head * (p.output_cstep / 4) + (size_t)(first + row) * packs + channel] = total;
    }
}

static int sdpa_cuda_launch_short_fp32(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                       const CudaMat* mask, CudaMat& output, float scale)
{
    if (query.w != value.w || (query.w != 64 && query.w != 128) || query.c > 65535 || key.h > 512 || query.h < 2)
        return 1;
    // Views must preserve vector alignment across all channel pitches.
    const uintptr_t ptrs = (uintptr_t)query.gpu_data | (uintptr_t)key.gpu_data | (uintptr_t)value.gpu_data | (uintptr_t)output.gpu_data;
    if ((ptrs & 15) || ((query.cstep | key.cstep | value.cstep | output.cstep) & 3))
        return 1;

    SDPACudaParam p = {};
    p.src_seqlen = query.h;
    p.dst_seqlen = key.h;
    p.num_heads_per_group = query.c / key.c;
    p.query_cstep = query.cstep;
    p.key_cstep = key.cstep;
    p.value_cstep = value.cstep;
    p.output_cstep = output.cstep;
    p.mask_cstep = mask && mask->c > 1 ? mask->cstep : 0;
    p.mask_w = mask ? mask->w : 0;
    p.scale = scale;
    const int rows = query.w == 64 ? 4 : 8;
    const int threads_per_block = rows * 32;
    const dim3 blocks_per_grid((query.h - 1) / rows + 1, query.c);
    auto kernel = query.w == 64
                ? (key.h <= 128 ? sdpa_short_fp32_kernel<64, 4, 128> : sdpa_short_fp32_kernel<64, 4, 512>)
                : (key.h <= 128 ? sdpa_short_fp32_kernel<128, 8, 128> : sdpa_short_fp32_kernel<128, 8, 512>);
    kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const float4*>(query.gpu_data), static_cast<const float4*>(key.gpu_data),
        static_cast<const float4*>(value.gpu_data), mask ? static_cast<const float*>(mask->gpu_data) : 0,
        static_cast<float4*>(output.gpu_data), p);
    sdpa_algorithm = "short_fp32";
    return sdpa_cuda_check_error();
}

// A four-warp block produces 64 complete FP32 query rows. Two shared
// tiles let each warp overlap its QK work with the V transfer, then its
// PV work with the next K transfer. No global score matrix is needed.
#if __CUDA_ARCH__ >= 800
template<int Pitch>
static __device__ __forceinline__ void sdpa_fused_fp32_copy(float4* tile, const float4* src)
{
    // Four consecutive groups of 128 vectors fill 32 rows of width 64.
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const int index = i * 128 + threadIdx.x;
        const int offset = (index / 16) * Pitch + (index & 15);
        const unsigned int addr = (unsigned int)__cvta_generic_to_shared(tile + offset);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" : : "r"(addr), "l"(src + index) : "memory");
    }
    asm volatile("cp.async.commit_group;" : : : "memory");
}
#endif // __CUDA_ARCH__ >= 800

static __global__ __launch_bounds__(128, 4) void sdpa_fused_fp32_kernel(const float4* __restrict__ query,
                                                                         const float4* __restrict__ key,
                                                                         const float4* __restrict__ value,
                                                                         float4* __restrict__ output,
                                                                         int dst_seqlen, int heads_per_group, float scale)
{
#if __CUDA_ARCH__ >= 800
    // The extra K vector moves successive rows to distinct shared banks.
    __shared__ float4 ktile[32 * 17];
    __shared__ float4 vtile[32 * 16];
    const int head = blockIdx.y;
    const int lane = threadIdx.x & 7;
    const int row = (threadIdx.x / 8) * 4;
    const size_t qbase = ((size_t)head * gridDim.x + blockIdx.x) * (64 * 16) + row * 16 + lane;
    const size_t kvbase = (size_t)(head / heads_per_group) * dst_seqlen * 16;
    key += kvbase;
    value += kvbase;
    sdpa_fused_fp32_copy<17>(ktile, key);

    // Eight lanes cooperate on four queries. Each lane holds two vectors
    // of each query across the entire reduction, plus eight output channels.
    float4 q[4][2];
    float4 acc[4][2] = {};
    float maximum[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    float denominator[4] = {};
    #pragma unroll
    for (int r = 0; r < 4; r++)
    {
        q[r][0] = query[qbase + r * 16];
        q[r][1] = query[qbase + r * 16 + 8];
    }

    // A common power-of-two factor bounds the unnormalized value sum.
    // It cancels against the denominator when writing the normalized output.
    const float weight_scale = ldexpf(1.f, __clz(dst_seqlen) - 32);
    for (int start = 0; start < dst_seqlen; start += 32)
    {
        asm volatile("cp.async.wait_group 0;" : : : "memory");
        __syncthreads();
        sdpa_fused_fp32_copy<16>(vtile, value + (size_t)start * 16);

        float scores[4][4] = {};
        #pragma unroll
        for (int s = 0; s < 2; s++)
        {
            // Static indices let the compiler overlap the four independent
            // dot products with the next shared-memory load.
            #pragma unroll 8
            for (int d = 0; d < 8; d++)
            {
                float4 k[4];
                #pragma unroll
                for (int i = 0; i < 4; i++)
                    k[i] = ktile[(i * 8 + lane) * 17 + s * 8 + d];

                #pragma unroll
                for (int r = 0; r < 4; r++)
                {
                    const float x = __shfl_sync(0xffffffffu, q[r][s].x, d, 8);
                    const float y = __shfl_sync(0xffffffffu, q[r][s].y, d, 8);
                    const float z = __shfl_sync(0xffffffffu, q[r][s].z, d, 8);
                    const float w = __shfl_sync(0xffffffffu, q[r][s].w, d, 8);
                    #pragma unroll
                    for (int i = 0; i < 4; i++)
                    {
                        float dot = fmaf(x, k[i].x, scores[r][i]);
                        dot = fmaf(y, k[i].y, dot);
                        dot = fmaf(z, k[i].z, dot);
                        scores[r][i] = fmaf(w, k[i].w, dot);
                    }
                }
            }
        }

        asm volatile("cp.async.wait_group 0;" : : : "memory");
        __syncthreads();
        if (start + 32 < dst_seqlen)
            sdpa_fused_fp32_copy<17>(ktile, key + (size_t)(start + 32) * 16);

        // Scale before selecting the maximum, including for negative scales.
        // Each lane retains its own denominator until the final tile.
        #pragma unroll
        for (int r = 0; r < 4; r++)
        {
            float m = maximum[r];
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                scores[r][i] *= scale;
                m = fmaxf(m, scores[r][i]);
            }
            #pragma unroll
            for (int offset = 4; offset; offset >>= 1)
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, offset, 8));

            const float correction = __expf(maximum[r] - m);
            maximum[r] = m;
            float partial = 0.f;
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const float weight = __expf(scores[r][i] - m) * weight_scale;
                scores[r][i] = weight;
                partial += weight;
            }
            denominator[r] = fmaf(denominator[r], correction, partial);
            #pragma unroll
            for (int s = 0; s < 2; s++)
            {
                acc[r][s].x *= correction;
                acc[r][s].y *= correction;
                acc[r][s].z *= correction;
                acc[r][s].w *= correction;
            }
        }

        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            #pragma unroll 8
            for (int j = 0; j < 8; j++)
            {
                const int base = (i * 8 + j) * 16 + lane;
                const float4 v[2] = {vtile[base], vtile[base + 8]};
                #pragma unroll
                for (int r = 0; r < 4; r++)
                {
                    const float weight = __shfl_sync(0xffffffffu, scores[r][i], j, 8);
                    #pragma unroll
                    for (int s = 0; s < 2; s++)
                    {
                        acc[r][s].x = fmaf(weight, v[s].x, acc[r][s].x);
                        acc[r][s].y = fmaf(weight, v[s].y, acc[r][s].y);
                        acc[r][s].z = fmaf(weight, v[s].z, acc[r][s].z);
                        acc[r][s].w = fmaf(weight, v[s].w, acc[r][s].w);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; r++)
    {
        float sum = denominator[r];
        #pragma unroll
        for (int offset = 4; offset; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset, 8);
        const float inv = 1.f / sum;
        #pragma unroll
        for (int s = 0; s < 2; s++)
        {
            const float4 a = acc[r][s];
            output[qbase + r * 16 + s * 8] = make_float4(a.x * inv, a.y * inv, a.z * inv, a.w * inv);
        }
    }
#endif // __CUDA_ARCH__ >= 800
}

static int sdpa_cuda_launch_fused_fp32(cudaStream_t stream, const CudaMat& query, const CudaMat& key,
                                       const CudaMat& value, CudaMat& output, float scale)
{
    // The caller has validated matching FP32 Q/K/V storage. CudaMat uses
    // pack1 here, so 64 contiguous floats are exactly 16 vectors per row.
    // Avoid a handful of long-running blocks for small query grids.
    if (query.w != 64 || value.w != 64 || query.h % 64 || key.h % 32 || query.c > 65535 || (size_t)query.h * query.c < 1024)
        return 1;
    const size_t query_step = (size_t)query.h * 64;
    const size_t key_step = (size_t)key.h * 64;
    if (query.cstep != query_step || output.cstep != query_step || key.cstep != key_step || value.cstep != key_step)
        return 1;

    // Offset views can have the same stride and allocator as whole tensors.
    const uintptr_t addresses = (uintptr_t)query.gpu_data | (uintptr_t)key.gpu_data | (uintptr_t)value.gpu_data | (uintptr_t)output.gpu_data;
    if (addresses % alignof(float4))
        return 1;

    // A pre-Ampere image has no cp.async implementation, including when its
    // PTX is compiled by the driver for a newer device.
    cudaFuncAttributes attr;
    const cudaError_t err = cudaFuncGetAttributes(&attr, sdpa_fused_fp32_kernel);
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  query fused FP32 kernel capability  %s", cudaGetErrorString(err));
        return -1;
    }
    if (attr.ptxVersion < 80 || attr.binaryVersion < 80)
        return 1;

    const int threads_per_block = 128;
    const dim3 blocks_per_grid(query.h / 64, query.c);
    sdpa_fused_fp32_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const float4*>(query.gpu_data), static_cast<const float4*>(key.gpu_data),
        static_cast<const float4*>(value.gpu_data), static_cast<float4*>(output.gpu_data),
        key.h, query.c / key.c, scale);
    sdpa_algorithm = "fused_fp32";
    return sdpa_cuda_check_error();
}

static int sdpa_cuda_launch_cublas_attention(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                             CudaMat& output, float scale, int num_heads_per_group,
                                             const SDPAWorkspace& workspace, CudaCompute& cmd, bool bf16, const CudaMat* mask = 0)
{
    const int src_seqlen = query.h;
    const int dst_seqlen = key.h;
    const int embed_dim = query.w;
    const int out_embed_dim = value.w;
    const int num_groups = key.c;

    if (dst_seqlen > 4096 || query.cstep != (size_t)src_seqlen * embed_dim
            || (query.elemsize == 2u && (key.cstep != (size_t)dst_seqlen * embed_dim || value.cstep != (size_t)dst_seqlen * out_embed_dim))
            || output.cstep != (size_t)src_seqlen * out_embed_dim)
        return 1;

    // Complete QK, softmax and PV on one tile before reusing its scores.
    const size_t tile_score_limit = sdpa_workspace_limit / (2 * sizeof(float));
    const int query_columns = src_seqlen * num_heads_per_group;
    // Align long FP32 score rows for both GEMMs. The padding is never part of softmax.
    const int score_ld = query.elemsize == 4u && dst_seqlen > 1024 ? (dst_seqlen + 7) / 8 * 8 : dst_seqlen;
    const int max_rows = (int)(tile_score_limit / score_ld);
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
    // A complete group preserves the mapping from score rows to mask heads.
    if (mask && (dst_seqlen > 1024 || tile_columns != query_columns))
        return 1;
    const size_t score_count = (size_t)tile_groups * tile_columns * score_ld;
    const int workspace_ret = sdpa_cuda_prepare_workspace(workspace, score_count + tile_groups * staging_stride);
    if (workspace_ret != 0)
        return workspace_ret;

    cublasHandle_t handle = nullptr;
    const int handle_ret = cmd.get_cublas_handle(handle, CUBLAS_PEDANTIC_MATH);
    if (handle_ret != 0)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  get cuBLAS handle returned %d", handle_ret);
        return handle_ret;
    }

    const float alpha = 1.f;
    const float beta = 0.f;
    float* scores = static_cast<float*>(workspace.buffer.gpu_data);
    // The six packed row widths preserve float4 alignment. Only a custom
    // workspace can supply an unaligned base for these score tiles.
    const bool packed_scores = workspace.allocator->type != CudaAllocator::Custom || (uintptr_t)scores % alignof(float4) == 0;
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
            sdpa_expand_qkv_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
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
            const long long score_stride = (long long)columns * score_ld;
            const float* queries = group_queries + (size_t)column * embed_dim;
            float* outputs = group_outputs + (size_t)column * out_embed_dim;

            cublasStatus_t status = sdpa_cuda_sgemm(
                handle, CUBLAS_OP_T, dst_seqlen, columns, embed_dim, &alpha,
                group_keys, embed_dim, key.cstep, queries, embed_dim, query_stride, &beta,
                scores, score_ld, score_stride, groups);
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
                if (mask)
                {
                    const size_t step = mask->c > 1 ? mask->cstep : 0;
                    const float* bias = static_cast<const float*>(mask->gpu_data) + group * num_heads_per_group * step;
                    auto kernel = dst_seqlen <= 128 ? sdpa_softmax_warp_kernel<4, false, true>
                                : dst_seqlen <= 256 ? sdpa_softmax_warp_kernel<8, false, true>
                                : dst_seqlen <= 512 ? sdpa_softmax_warp_kernel<16, false, true> : sdpa_softmax_warp_kernel<32, false, true>;
                    kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                        scores, rows, dst_seqlen, scale, bias, mask->w, step, src_seqlen);
                }
                else if (dst_seqlen == 64)
                    sdpa_softmax_warp_kernel<2, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, dst_seqlen, scale);
                else if (packed_scores && dst_seqlen == 128)
                    sdpa_softmax_packed_kernel<1><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, scale);
                else if (packed_scores && dst_seqlen == 256)
                    sdpa_softmax_packed_kernel<2><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, scale);
                else if (packed_scores && dst_seqlen == 512)
                    sdpa_softmax_packed_kernel<4><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, scale);
                else if (packed_scores && dst_seqlen == 1024)
                    sdpa_softmax_packed_kernel<2, 4><<<rows, threads_per_block, 0, stream>>>(scores, rows, scale);
                else if (dst_seqlen <= 128)
                    sdpa_softmax_warp_kernel<4><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, dst_seqlen, scale);
                else if (dst_seqlen <= 256)
                    sdpa_softmax_warp_kernel<8><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, dst_seqlen, scale);
                else if (dst_seqlen <= 512)
                    sdpa_softmax_warp_kernel<16><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, dst_seqlen, scale);
                else
                    sdpa_softmax_warp_kernel<32><<<blocks_per_grid, threads_per_block, 0, stream>>>(scores, rows, dst_seqlen, scale);
            }
            else if (packed_scores && dst_seqlen == 2048)
                sdpa_softmax_packed_kernel<2, 8><<<rows, 256, 0, stream>>>(scores, rows, scale);
            else if (packed_scores && dst_seqlen == 4096)
                sdpa_softmax_packed_kernel<4, 8><<<rows, 256, 0, stream>>>(scores, rows, scale);
            else if (dst_seqlen <= 2048)
            {
                sdpa_softmax_rows_kernel<128, 16><<<rows, 128, 0, stream>>>(scores, dst_seqlen, score_ld, scale);
            }
            else
            {
                sdpa_softmax_rows_kernel<256, 16><<<rows, 256, 0, stream>>>(scores, dst_seqlen, score_ld, scale);
            }
            if (sdpa_cuda_check_error() != 0)
                return -1;

            status = sdpa_cuda_sgemm(
                handle, CUBLAS_OP_N, out_embed_dim, columns, dst_seqlen, &alpha,
                group_values, out_embed_dim, value.cstep, scores, score_ld, score_stride, &beta,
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
            sdpa_store_output_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                group_outputs, static_cast<unsigned short*>(output.gpu_data) + group * output_stride, output_count, bf16);
            if (sdpa_cuda_check_error() != 0)
                return -1;
        }
    }
    return 0;
}

struct SDPACacheCopy
{
    void* dst;
    const void* past;
    const void* current;
    size_t dst_step;
    size_t past_step;
    size_t current_step;
    size_t prefix;
    size_t count;
};

static SDPACacheCopy sdpa_cache_copy(CudaMat& dst, const CudaMat& past, const CudaMat& current, bool include_prefix = false)
{
    // A reused cache already contains the prefix. When growing, copy the
    // valid history and append the new rows in the same launch.
    const size_t history = (size_t)(dst.h - current.h) * current.w;
    const size_t skip = !include_prefix && dst.gpu_data == past.gpu_data ? history : 0;
    return {(unsigned char*)dst.gpu_data + skip * dst.elemsize, past.gpu_data, current.gpu_data,
            dst.cstep, past.cstep, current.cstep, history - skip, (size_t)dst.h * dst.w - skip};
}

template<typename Word, int Lanes = 1>
static __global__ void sdpa_append_kv_kernel(SDPACacheCopy key, SDPACacheCopy value, int channels)
{
    const SDPACacheCopy copy = blockIdx.z == 0 ? key : value;
    const size_t prefix = copy.prefix / Lanes;
    const size_t count = copy.count / Lanes;
    const size_t start = blockIdx.x * blockDim.x + threadIdx.x;
    for (size_t q = blockIdx.y; q < channels; q += gridDim.y)
    {
        Word* dst = (Word*)copy.dst + q * (copy.dst_step / Lanes);
        const Word* current = (const Word*)copy.current + q * (copy.current_step / Lanes);
        for (size_t i = start; i < count; i += blockDim.x * gridDim.x)
            dst[i] = i < prefix ? ((const Word*)copy.past)[q * (copy.past_step / Lanes) + i] : current[i - prefix];
    }
}

static bool sdpa_cache_aligned(const SDPACacheCopy& copy, int lanes)
{
    return ((copy.count | copy.prefix | copy.dst_step | copy.past_step | copy.current_step) % lanes) == 0
           && (((uintptr_t)copy.dst | (uintptr_t)copy.past | (uintptr_t)copy.current) & 15) == 0;
}

static int sdpa_cuda_append_kv(cudaStream_t stream, const SDPACacheCopy& key, const SDPACacheCopy& value, int channels, size_t elemsize)
{
    const int threads_per_block = 128;
    const size_t largest = std::max(key.count, value.count);
    const int lanes = (int)(16 / elemsize);
    const bool vectorize = largest >= (size_t)threads_per_block * lanes
                           && sdpa_cache_aligned(key, lanes) && sdpa_cache_aligned(value, lanes);
    const size_t work = vectorize ? largest / lanes : largest;
    const int blocks = (int)std::min((size_t)4096, (work - 1) / threads_per_block + 1);
    const dim3 blocks_per_grid(blocks, std::min(channels, 65535), 2);
    if (vectorize)
    {
        auto kernel = elemsize == 2u ? sdpa_append_kv_kernel<uint4, 8> : sdpa_append_kv_kernel<uint4, 4>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(key, value, channels);
    }
    else if (elemsize == 2u)
        sdpa_append_kv_kernel<unsigned short><<<blocks_per_grid, threads_per_block, 0, stream>>>(key, value, channels);
    else
        sdpa_append_kv_kernel<float><<<blocks_per_grid, threads_per_block, 0, stream>>>(key, value, channels);
    return sdpa_cuda_check_error();
}

#if NCNN_INT8
// These are NCNN's model-requested dynamic INT8 products. Unlike the
// adaptive flash path, both QK and PV use signed bytes and INT32 sums.
struct SDPAInt8
{
    int width;
    int key_stride;
    int channels;
    int queries;
    int length;
    int heads_per_group;
    int query_words;
    int probability_words;
    size_t query_step;
    size_t key_step;
    size_t value_step;
    size_t output_step;
    size_t mask_step;
    int mask_width;
    float scale;
    int* q;
    int* k;
    int* v;
    int* probabilities;
    float* scores;
    float* q_scales;
    float* k_scales;
    float* v_scales;
};

static __device__ __forceinline__ float sdpa_int8_scale(float absmax)
{
    return absmax == 0.f ? 1.f : __fdiv_rn(127.f, absmax);
}

static __device__ __forceinline__ int sdpa_int8_quantize(float x, float scale)
{
    return max(-127, min(127, (int)roundf(__fmul_rn(x, scale))));
}

static __device__ __forceinline__ int sdpa_int8_pack(const float* src, int valid, int stride, float scale)
{
    unsigned int word = 0;
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const unsigned int x = i < valid ? sdpa_int8_quantize(src[(size_t)i * stride], scale) : 0;
        word |= (x & 255u) << (8 * i);
    }
    return (int)word;
}

static __device__ __forceinline__ int sdpa_int8_dot(int a, int b, int sum)
{
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, sum);
#else
    #pragma unroll
    for (int i = 0; i < 4; i++)
        sum += (signed char)(a >> (8 * i)) * (signed char)(b >> (8 * i));
    return sum;
#endif
}

template<bool Maximum>
static __device__ __forceinline__ float sdpa_int8_reduce(float x)
{
    __shared__ float partial[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    x = Maximum ? sdpa_cuda_warp_max(x) : sdpa_cuda_warp_sum(x);
    if (!lane)
        partial[warp] = x;
    __syncthreads();
    x = lane < blockDim.x / 32 ? partial[lane] : Maximum ? -FLT_MAX : 0.f;
    x = Maximum ? sdpa_cuda_warp_max(x) : sdpa_cuda_warp_sum(x);
    return __shfl_sync(0xffffffffu, x, 0);
}

// Scan K and V in parallel over each head. Cache growth and the first
// reduction consume the same FP32 values, including a reused prefix.
template<typename T, int Lanes>
static __global__ void sdpa_int8_max_kernel(SDPACacheCopy key, SDPACacheCopy value, float* maxima)
{
    const SDPACacheCopy copy = blockIdx.z ? value : key;
    const int group = blockIdx.x;
    const size_t prefix = copy.prefix / Lanes;
    const size_t count = copy.count / Lanes;
    const T* past = static_cast<const T*>(copy.past);
    const T* current = static_cast<const T*>(copy.current) + group * (copy.current_step / Lanes);
    T* dst = static_cast<T*>(copy.dst);
    float absmax = 0.f;
    for (size_t i = blockIdx.y * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.y)
    {
        const T x = i < prefix ? past[group * (copy.past_step / Lanes) + i] : current[i - prefix];
        if (dst && (i >= prefix || dst != past))
            dst[group * (copy.dst_step / Lanes) + i] = x;
        if constexpr (Lanes == 4)
            absmax = fmaxf(absmax, fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))));
        else
            absmax = fmaxf(absmax, fabsf(x));
    }
    absmax = sdpa_int8_reduce<true>(absmax);
    if (!threadIdx.x)
        maxima[(blockIdx.z * gridDim.x + group) * gridDim.y + blockIdx.y] = absmax;
}

// Without a cache, the CPU quantizes only the first Q.w elements of
// each physical K row. Exclude the suffix even from the group scale.
static __global__ void sdpa_int8_strided_max_kernel(const float* key, const float* value, float* maxima, SDPAInt8 p)
{
    const int group = blockIdx.x;
    const bool is_key = blockIdx.z == 0;
    const float* src = is_key ? key + group * p.key_step : value + group * p.value_step;
    const int stride = is_key ? p.key_stride : p.channels;
    const int width = is_key ? p.width : p.channels;
    float absmax = 0.f;
    for (size_t row = blockIdx.y * (blockDim.x / 32) + threadIdx.x / 32; row < p.length; row += gridDim.y * (blockDim.x / 32))
    {
        const float* ptr = src + row * stride;
        for (size_t col = threadIdx.x & 31; col < width; col += 32)
            absmax = fmaxf(absmax, fabsf(ptr[col]));
    }
    absmax = sdpa_int8_reduce<true>(absmax);
    if (!threadIdx.x)
        maxima[(blockIdx.z * gridDim.x + group) * gridDim.y + blockIdx.y] = absmax;
}

// K is transposed by packed words. A warp can now read one word
// from 32 different keys in one coalesced operation. V is packed down
// the sequence so each DP4A consumes four probabilities at a time.
static __global__ void sdpa_int8_kv_kernel(const float* key, const float* value, const float* maxima, SDPAInt8 p)
{
    const int group = blockIdx.x;
    const bool is_key = blockIdx.z == 0;
    const float* src = is_key ? key + group * p.key_step : value + group * p.value_step;
    const int width = is_key ? p.width : p.channels;
    const int tid = threadIdx.x;
    const float part = tid < gridDim.y ? maxima[(blockIdx.z * gridDim.x + group) * gridDim.y + tid] : 0.f;
    const float scale = sdpa_int8_scale(sdpa_int8_reduce<true>(part));
    if (!tid && !blockIdx.y)
        (is_key ? p.k_scales : p.v_scales)[group] = scale;

    if (is_key)
    {
        __shared__ int packed[32][33];
        int* out = p.k + (size_t)group * p.query_words * p.length;
        const int x = tid & 31;
        const int y = tid >> 5;
        for (int start = blockIdx.y * 32; start < p.length; start += gridDim.y * 32)
        {
            for (int w = 0; w < p.query_words; w += 32)
            {
                const int col = (w + x) * 4;
                #pragma unroll
                for (int i = y; i < 32; i += 8)
                {
                    if (col < width && start + i < p.length)
                        packed[i][x] = sdpa_int8_pack(src + (size_t)(start + i) * p.key_stride + col, width - col, 1, scale);
                }
                __syncthreads();
                #pragma unroll
                for (int i = y; i < 32; i += 8)
                {
                    if (w + i < p.query_words && start + x < p.length)
                        out[(size_t)(w + i) * p.length + start + x] = packed[x][i];
                }
                __syncthreads();
            }
        }
    }
    else
    {
        const int words = p.probability_words * width;
        int* out = p.v + (size_t)group * words;
        for (int i = blockIdx.y * blockDim.x + tid; i < words; i += gridDim.y * blockDim.x)
        {
            const int row = i / width * 4;
            const int col = i % width;
            out[i] = sdpa_int8_pack(src + (size_t)row * width + col, p.length - row, width, scale);
        }
    }
}

static __global__ void sdpa_int8_query_kernel(const float* query, SDPAInt8 p, int first)
{
    const int row = first + blockIdx.x;
    const float* src = query + (row / p.queries) * p.query_step + (size_t)(row % p.queries) * p.width;
    float absmax = 0.f;
    for (int i = threadIdx.x; i < p.width; i += blockDim.x)
        absmax = fmaxf(absmax, fabsf(src[i]));
    const float scale = sdpa_int8_scale(sdpa_int8_reduce<true>(absmax));
    if (!threadIdx.x)
        p.q_scales[blockIdx.x] = scale;
    for (int i = threadIdx.x; i < p.query_words; i += blockDim.x)
        p.q[(size_t)blockIdx.x * p.query_words + i] = sdpa_int8_pack(src + i * 4, p.width - i * 4, 1, scale);
}

static __global__ void sdpa_int8_qk_kernel(const float* mask, SDPAInt8 p, int first)
{
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= p.length)
        return;
    const int row = first + blockIdx.y;
    const int head = row / p.queries;
    const int group = head / p.heads_per_group;
    const int* q = p.q + (size_t)blockIdx.y * p.query_words;
    const int* k = p.k + (size_t)group * p.length * p.query_words + col;
    int sum = 0;
    #pragma unroll 8
    for (int i = 0; i < p.query_words; i++)
        sum = sdpa_int8_dot(q[i], k[(size_t)i * p.length], sum);
    const float descale = __fdiv_rn(1.f, p.q_scales[blockIdx.y] * p.k_scales[group]);
    const float score = __fmul_rn(sum * descale, p.scale);
    const float bias = mask ? mask[head * p.mask_step + (size_t)(row % p.queries) * p.mask_width + col] : 0.f;
    p.scores[(size_t)blockIdx.y * p.length + col] = score + bias;
}

// For short contexts keep the quantized query and the probabilities
// on chip. Each thread owns one key in each strip of the score row.
template<int Threads, int Strips>
static __global__ void sdpa_int8_fused_kernel(const float* query, const float* mask, float* output, SDPAInt8 p)
{
    __shared__ int q[64];
    __shared__ int probabilities[Threads * Strips / 4];
    const int tid = threadIdx.x;
    const int row = blockIdx.x % p.queries;
    const int head = blockIdx.x / p.queries;
    const int group = head / p.heads_per_group;
    const float* src = query + head * p.query_step + (size_t)row * p.width;
    float qmax = 0.f;
    for (int i = tid; i < p.width; i += Threads)
        qmax = fmaxf(qmax, fabsf(src[i]));
    const float qscale = sdpa_int8_scale(sdpa_int8_reduce<true>(qmax));
    if (tid < p.query_words)
        q[tid] = sdpa_int8_pack(src + tid * 4, p.width - tid * 4, 1, qscale);
    __syncthreads();

    const int* k = p.k + (size_t)group * p.query_words * p.length;
    int dot[Strips] = {};
    #pragma unroll 4
    for (int i = 0; i < p.query_words; i++)
    {
        const int a = q[i];
        #pragma unroll
        for (int j = 0; j < Strips; j++)
        {
            const int col = j * Threads + tid;
            if (col < p.length)
                dot[j] = sdpa_int8_dot(a, k[(size_t)i * p.length + col], dot[j]);
        }
    }
    const float descale = __fdiv_rn(1.f, qscale * p.k_scales[group]);
    float scores[Strips];
    float maximum = -FLT_MAX;
    #pragma unroll
    for (int j = 0; j < Strips; j++)
    {
        const int col = j * Threads + tid;
        const float bias = mask && col < p.length ? mask[head * p.mask_step + (size_t)row * p.mask_width + col] : 0.f;
        scores[j] = col < p.length ? __fmul_rn(dot[j] * descale, p.scale) + bias : -FLT_MAX;
        maximum = fmaxf(maximum, scores[j]);
    }
    maximum = sdpa_int8_reduce<true>(maximum);
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < Strips; j++)
    {
        scores[j] = j * Threads + tid < p.length ? expf(scores[j] - maximum) : 0.f;
        sum += scores[j];
    }
    sum = sdpa_int8_reduce<false>(sum);
    const float pscale = sdpa_int8_scale(__fdiv_rn(1.f, sum));
    #pragma unroll
    for (int j = 0; j < Strips; j++)
        reinterpret_cast<signed char*>(probabilities)[j * Threads + tid] = (signed char)sdpa_int8_quantize(__fdiv_rn(scores[j], sum), pscale);
    __syncthreads();

    const int* v = p.v + (size_t)group * p.probability_words * p.channels;
    const float out_scale = __fdiv_rn(1.f, pscale * p.v_scales[group]);
    for (int col = tid; col < p.channels; col += Threads)
    {
        int acc = 0;
        #pragma unroll 8
        for (int i = 0; i < p.probability_words; i++)
            acc = sdpa_int8_dot(probabilities[i], v[(size_t)i * p.channels + col], acc);
        output[head * p.output_step + (size_t)row * p.channels + col] = acc * out_scale;
    }
}

// Softmax stays in FP32. The maximum probability is exactly 1/sum,
// since the largest shifted score is zero. Keep both divisions before
// rounding to reproduce NCNN's quantization near half-integer thresholds.
static __global__ void sdpa_int8_softmax_kernel(SDPAInt8 p)
{
    float* row = p.scores + (size_t)blockIdx.x * p.length;
    float maximum = -FLT_MAX;
    for (int j = threadIdx.x; j < p.length; j += blockDim.x)
        maximum = fmaxf(maximum, row[j]);
    maximum = sdpa_int8_reduce<true>(maximum);
    float sum = 0.f;
    for (int j = threadIdx.x; j < p.length; j += blockDim.x)
    {
        const float x = expf(row[j] - maximum);
        row[j] = x;
        sum += x;
    }
    sum = sdpa_int8_reduce<false>(sum);
    const float scale = sdpa_int8_scale(__fdiv_rn(1.f, sum));
    if (!threadIdx.x)
        p.q_scales[blockIdx.x] = scale;
    for (int j = threadIdx.x; j < p.probability_words; j += blockDim.x)
    {
        unsigned int word = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int col = j * 4 + i;
            if (col < p.length)
                word |= (unsigned int)sdpa_int8_quantize(__fdiv_rn(row[col], sum), scale) << (i * 8);
        }
        p.probabilities[(size_t)blockIdx.x * p.probability_words + j] = (int)word;
    }
}

static __global__ void sdpa_int8_pv_kernel(float* output, SDPAInt8 p, int first)
{
    // Split long sequence reductions across eight warps per output tile.
    __shared__ int partial[8][32];
    const int row = first + blockIdx.y;
    const int head = row / p.queries;
    const int group = head / p.heads_per_group;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col = blockIdx.x * 32 + lane;
    const int* prob = p.probabilities + (size_t)blockIdx.y * p.probability_words;
    const int* v = p.v + (size_t)group * p.probability_words * p.channels;
    int sum = 0;
    if (col < p.channels)
    {
        #pragma unroll 4
        for (int i = warp; i < p.probability_words; i += 8)
            sum = sdpa_int8_dot(prob[i], v[(size_t)i * p.channels + col], sum);
    }
    partial[warp][lane] = sum;
    __syncthreads();
    if (!warp && col < p.channels)
    {
        #pragma unroll
        for (int i = 1; i < 8; i++)
            sum += partial[i][lane];
        const float descale = __fdiv_rn(1.f, p.q_scales[blockIdx.y] * p.v_scales[group]);
        output[head * p.output_step + (size_t)(row % p.queries) * p.channels + col] = sum * descale;
    }
}

static int sdpa_cuda_launch_dynamic_int8(cudaStream_t stream, const CudaMat& query, const CudaMat& key, const CudaMat& value,
                                         const CudaMat* mask, CudaMat& output, float scale, const SDPAWorkspace& workspace,
                                         const SDPACacheCopy& key_copy, const SDPACacheCopy& value_copy)
{
    SDPAInt8 p = {};
    p.width = query.w;
    p.key_stride = key.w;
    p.channels = value.w;
    p.queries = query.h;
    p.length = key.h;
    p.heads_per_group = query.c / key.c;
    p.query_words = (query.w - 1) / 4 + 1;
    p.probability_words = (key.h - 1) / 4 + 1;
    p.query_step = query.cstep;
    p.key_step = key.cstep;
    p.value_step = value.cstep;
    p.output_step = output.cstep;
    p.mask_step = mask && mask->c > 1 ? mask->cstep : 0;
    p.mask_width = mask ? mask->w : 0;
    p.scale = scale;

    // Cache quantized K/V once per group. Bound the quadratic score matrix
    // by recycling a tile of rows on the command's stream.
    const int splits = std::min(256, (key.h - 1) / 32 + 1);
    const size_t metadata = 2u + 2u * splits;
    const size_t row_words = (size_t)p.query_words + p.probability_words + p.length + 1;
    const size_t key_words = (size_t)p.query_words * p.length;
    const size_t value_words = (size_t)p.probability_words * p.channels;
    if (query.h > INT_MAX / query.c || row_words > INT_MAX || key_words + value_words + metadata > (INT_MAX - row_words) / key.c)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  dynamic INT8 workspace exceeds tensor index range");
        return -100;
    }
    const int rows = query.c * query.h;
    const bool fused = p.width <= 256 && (key.h <= 256 || (key.h <= 1024 && rows >= 128));
    const size_t kv_words = (key_words + value_words + metadata) * key.c;
    const size_t tile_budget = std::min((size_t)INT_MAX - kv_words, sdpa_workspace_limit / sizeof(float));
    const int tile_rows = fused ? 0 : std::min(std::min(rows, 65535), std::max(1, (int)(tile_budget / row_words)));
    workspace.buffer.create((int)(kv_words + tile_rows * row_words), sizeof(float), workspace.allocator);
    if (workspace.buffer.empty())
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  dynamic INT8 workspace allocation failed");
        return -100;
    }
    p.k = static_cast<int*>(workspace.buffer.gpu_data);
    p.v = p.k + key_words * key.c;
    float* maxima = reinterpret_cast<float*>(p.v + value_words * key.c);
    p.k_scales = maxima + 2 * splits * key.c;
    p.v_scales = p.k_scales + key.c;
    p.q = reinterpret_cast<int*>(p.v_scales + key.c);
    p.probabilities = p.q + tile_rows * p.query_words;
    p.q_scales = reinterpret_cast<float*>(p.probabilities + tile_rows * p.probability_words);
    p.scores = p.q_scales + tile_rows;

    sdpa_algorithm = fused ? "dynamic_int8_fused" : "dynamic_int8";
    const int threads_per_block = 256;
    const dim3 blocks_per_grid(key.c, splits, 2);
    if (key.w == query.w)
    {
        const bool aligned = sdpa_cache_aligned(key_copy, 4) && sdpa_cache_aligned(value_copy, 4);
        auto reduce = aligned ? sdpa_int8_max_kernel<float4, 4> : sdpa_int8_max_kernel<float, 1>;
        reduce<<<blocks_per_grid, threads_per_block, 0, stream>>>(key_copy, value_copy, maxima);
    }
    else
    {
        sdpa_int8_strided_max_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(key.gpu_data), static_cast<const float*>(value.gpu_data), maxima, p);
    }
    if (sdpa_cuda_check_error() != 0)
        return -1;
    sdpa_int8_kv_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const float*>(key.gpu_data), static_cast<const float*>(value.gpu_data), maxima, p);
    if (sdpa_cuda_check_error() != 0)
        return -1;
    if (fused)
    {
        auto kernel = key.h <= 128 ? sdpa_int8_fused_kernel<128, 1>
                    : key.h <= 256 ? sdpa_int8_fused_kernel<128, 2> : sdpa_int8_fused_kernel<256, 4>;
        kernel<<<rows, key.h <= 256 ? 128 : 256, 0, stream>>>(
            static_cast<const float*>(query.gpu_data), mask ? static_cast<const float*>(mask->gpu_data) : 0,
            static_cast<float*>(output.gpu_data), p);
        return sdpa_cuda_check_error();
    }
    for (int first = 0; first < rows;)
    {
        const int count = std::min(rows - first, tile_rows);
        sdpa_int8_query_kernel<<<count, 128, 0, stream>>>(static_cast<const float*>(query.gpu_data), p, first);
        if (sdpa_cuda_check_error() != 0)
            return -1;
        const dim3 qk_blocks((key.h - 1) / 128 + 1, count);
        sdpa_int8_qk_kernel<<<qk_blocks, 128, 0, stream>>>(
            mask ? static_cast<const float*>(mask->gpu_data) : 0, p, first);
        if (sdpa_cuda_check_error() != 0)
            return -1;
        sdpa_int8_softmax_kernel<<<count, threads_per_block, 0, stream>>>(p);
        if (sdpa_cuda_check_error() != 0)
            return -1;
        const dim3 pv_blocks((value.w - 1) / 32 + 1, count);
        sdpa_int8_pv_kernel<<<pv_blocks, threads_per_block, 0, stream>>>(static_cast<float*>(output.gpu_data), p, first);
        if (sdpa_cuda_check_error() != 0)
            return -1;
        first += count;
    }
    return 0;
}
#endif // NCNN_INT8

int SDPA_cuda::create_or_grow_cuda_cache(const CudaMat& cache, CudaMat& new_cache, int new_seqlen,
                                        int num_kv_heads, int head_dim, size_t elemsize, const Option& opt)
{
    CudaAllocator* allocator = opt.kvcache_cudaallocator ? opt.kvcache_cudaallocator : opt.blob_cudaallocator;
    const int output_capacity = !new_cache.empty() && new_cache.allocator == allocator ? (int)(new_cache.cstep / new_cache.w) : 0;
    if (output_capacity >= new_seqlen && new_cache.w == head_dim && new_cache.c == num_kv_heads && new_cache.elemsize == elemsize
            && new_cache.gpu_data != cache.gpu_data)
    {
        // A destination view can end before the last channel's full pitch.
        // Check the valid span reported for the view before extending it.
        const size_t available = new_cache.alloc_bytes / elemsize;
        const size_t required = (size_t)new_seqlen * head_dim;
        if (required <= available && (size_t)(num_kv_heads - 1) <= (available - required) / new_cache.cstep)
        {
            new_cache.h = new_seqlen;
            return 0;
        }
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

    grown.h = new_seqlen;
    new_cache = grown;
    return 0;
}

int SDPA_cuda::sdpa_cuda(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs,
                            CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    sdpa_algorithm = "generic";
    const CudaMat& query = input_blobs[0];
    const CudaMat& cur_key = input_blobs[1];
    const CudaMat& cur_value = input_blobs[2];
    const CudaMat* mask = attn_mask ? &input_blobs[3] : 0;
    const CudaMat* past_key = kv_cache ? &input_blobs[attn_mask ? 4 : 3] : 0;
    const CudaMat* past_value = kv_cache ? &input_blobs[attn_mask ? 5 : 4] : 0;

    if (query.dims != 3 || cur_key.dims != 3 || cur_value.dims != 3
            || query.w <= 0 || query.h <= 0 || query.c <= 0
            || cur_key.h <= 0 || cur_key.c <= 0 || cur_value.w <= 0 || cur_value.h <= 0 || cur_value.c <= 0)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  Q, K and V require positive three-dimensional shapes");
        return -1;
    }
    const bool wider_key = int8_scale_term && !kv_cache && cur_key.w > query.w;
    if ((query.w != cur_key.w && !wider_key) || cur_key.h != cur_value.h || cur_key.c != cur_value.c
            || query.c % cur_key.c != 0)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  mismatched Q/K/V dimensions or head groups");
        return -1;
    }
    const bool past_cache_empty = kv_cache && past_key->empty() && past_value->empty();
    const int past_seqlen = kv_cache && !past_cache_empty ? past_key->h : 0;
    if (past_seqlen < 0 || cur_key.h > INT_MAX - past_seqlen)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  invalid combined KV length");
        return -1;
    }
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
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  past key and value dimensions do not match current K/V");
        return -1;
    }

    // Commands on different streams must not share mutable scratch storage.
    CudaMat local_workspace;
    CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
    if (!allocator)
    {
        NCNN_LOGE("  *  CUDA SDPA forward failed  workspace allocator unavailable");
        return -100;
    }
    const SDPAWorkspace workspace = {local_workspace, allocator};
    const float actual_scale = scale == 0.f ? (float)(1.0 / sqrt((double)query.w)) : scale;

    CudaMat key = cur_key;
    CudaMat value = cur_value;
    if (kv_cache)
    {
        CudaMat& cached_key = output_blobs[1];
        CudaMat& cached_value = output_blobs[2];
        auto prepare_cache = [&](const CudaMat& past, CudaMat& cache, int width) {
            const int ret = create_or_grow_cuda_cache(past, cache, dst_seqlen, cur_key.c, width, query.elemsize, opt);
            if (ret != 0)
                return ret;

            // The fused writes may alias their own history, but must not
            // overwrite the other cache or any input still being read.
            bool conflict = cached_key.gpu_data == cached_value.gpu_data || cache.gpu_data == output_blobs[0].gpu_data;
            for (const CudaMat& input : input_blobs)
                if (&input != &past && input.gpu_data == cache.gpu_data)
                    conflict = true;
            if (!conflict)
                return 0;

            cache.release();
            return create_or_grow_cuda_cache(CudaMat(), cache, dst_seqlen, cur_key.c, width, query.elemsize, opt);
        };
        int ret = prepare_cache(*past_key, cached_key, cur_key.w);
        if (ret != 0)
            return ret;
        ret = prepare_cache(*past_value, cached_value, cur_value.w);
        if (ret != 0)
            return ret;

#if NCNN_INT8
        if (int8_scale_term)
            return sdpa_cuda_launch_dynamic_int8(stream, query, cached_key, cached_value, mask, output_blobs[0], actual_scale, workspace,
                                                 sdpa_cache_copy(cached_key, *past_key, cur_key, true),
                                                 sdpa_cache_copy(cached_value, *past_value, cur_value, true));
#endif

        // Long grouped decode can relocate both caches during attention,
        // saving the prefix copy launch and a second pass over the history.
        // Keep the existing append for in-place reuse and mixed mask types.
        if (query.h == 1 && cur_key.h == 1 && past_seqlen >= 1024 && query.w == 128 && cur_value.w == 128
            && cached_key.gpu_data != past_key->gpu_data && cached_value.gpu_data != past_value->gpu_data
            && (!mask || mask->elemsize == query.elemsize)
            && cur_key.refcount && cur_value.refcount && cached_key.refcount && cached_value.refcount)
        {
            const SDPADecodeAppend cache = {
                {cur_key.gpu_data, cached_key.gpu_data, cur_key.cstep, cached_key.cstep},
                {cur_value.gpu_data, cached_value.gpu_data, cur_value.cstep, cached_value.cstep}};
            const int heads_per_group = query.c / cur_key.c;
            if (query.elemsize == 4u)
                ret = sdpa_cuda_launch_split_attention<float, float>(
                    stream, query, *past_key, *past_value, mask, output_blobs[0], actual_scale, heads_per_group, workspace, cache);
            else if (opt.use_bf16_storage)
                ret = sdpa_cuda_launch_split_attention<SDPABFloat, SDPABFloat>(
                    stream, query, *past_key, *past_value, mask, output_blobs[0], actual_scale, heads_per_group, workspace, cache);
            else
                ret = sdpa_cuda_launch_split_attention<__half, __half>(
                    stream, query, *past_key, *past_value, mask, output_blobs[0], actual_scale, heads_per_group, workspace, cache);
            if (ret != 1)
                return ret;
        }

        ret = sdpa_cuda_append_kv(stream, sdpa_cache_copy(cached_key, *past_key, cur_key),
                                  sdpa_cache_copy(cached_value, *past_value, cur_value), cur_key.c, cur_key.elemsize);
        if (ret != 0)
            return ret;

        key = cached_key;
        value = cached_value;
    }

#if NCNN_INT8
    if (int8_scale_term)
    {
        const SDPACacheCopy key_src = {0, 0, key.gpu_data, 0, 0, key.cstep, 0, (size_t)key.w * key.h};
        const SDPACacheCopy value_src = {0, 0, value.gpu_data, 0, 0, value.cstep, 0, (size_t)value.w * value.h};
        return sdpa_cuda_launch_dynamic_int8(stream, query, key, value, mask, output_blobs[0], actual_scale, workspace, key_src, value_src);
    }
#endif

    if (query.elemsize == 2u || (mask && mask->elemsize == 2u))
    {
        const int heads_per_group = query.c / key.c;
        // A wider head uses at least two warps. Keep short attention
        // on the generic path unless there are multiple K tiles to reuse.
        const bool wide_qk = query.w == 192 && value.w == 128 && (query.h >= 32 || key.h >= 64);
        // Wider QK heads can share the existing flash reduction while
        // slicing V into complete 128- or 96-channel output fragments.
        const bool wide_128 = (query.w == 256 || query.w == 512) && value.w % 128 == 0 && value.w <= 512;
        const bool wide_96 = query.w == 256 && value.w % 96 == 0 && value.w <= 384;
        const bool exact_flash = wide_qk || wide_128 || wide_96 || (query.w == value.w && (query.w == 64 || query.w == 128));
        const bool padded_flash = !mask && query.w >= 64 && query.w <= 128 && value.w >= 64 && value.w <= 128 && ((query.w | value.w) & 7) == 0;
        if (query.elemsize == 2u && (exact_flash || padded_flash) && query.h >= 16 && key.h >= 16 && key.h <= INT_MAX - 63 && query.c <= 65535
                && ((query.cstep | key.cstep | value.cstep | output_blobs[0].cstep) & 7) == 0
                && (((uintptr_t)query.gpu_data | (uintptr_t)key.gpu_data | (uintptr_t)value.gpu_data | (uintptr_t)output_blobs[0].gpu_data) & 15) == 0)
        {
            int ret;
            if (query.w == 128 && value.w == 128)
            {
                if (!mask && !kv_cache && query.h >= 8192 && query.h == key.h && heads_per_group == 1 && scale == 0.f
                    && opt.use_int8_inference && opt.use_int8_arithmetic && !(featmask & (1 << 3)))
                {
                    ret = opt.use_bf16_storage
                        ? sdpa_cuda_launch_int8<SDPABFloat, true>(stream, query, key, value, output_blobs[0], actual_scale, workspace)
                        : sdpa_cuda_launch_int8<__half, false>(stream, query, key, value, output_blobs[0], actual_scale, workspace);
                    if (ret != 1)
                        return ret;
                }

                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<128, true>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask)
                    : sdpa_cuda_launch_flash<128, false>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask);
            }
            else if (wide_128 && query.w == 256)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<128, true, false, 256>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask, &workspace)
                    : sdpa_cuda_launch_flash<128, false, false, 256>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask, &workspace);
            else if (wide_96)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<96, true, false, 256>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask, &workspace)
                    : sdpa_cuda_launch_flash<96, false, false, 256>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask, &workspace);
            else if (wide_128)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<128, true, false, 512>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask, &workspace)
                    : sdpa_cuda_launch_flash<128, false, false, 512>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask, &workspace);
            else if (wide_qk)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<128, true, false, 192>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask)
                    : sdpa_cuda_launch_flash<128, false, false, 192>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask);
            else if (query.w == 64 && value.w == 64)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<64, true>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask)
                    : sdpa_cuda_launch_flash<64, false>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, mask);
            else if (query.w <= 96 && value.w <= 96)
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<96, true, true>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group)
                    : sdpa_cuda_launch_flash<96, false, true>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group);
            else
                ret = opt.use_bf16_storage
                    ? sdpa_cuda_launch_flash<128, true, true>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group)
                    : sdpa_cuda_launch_flash<128, false, true>(stream, query, key, value, output_blobs[0], actual_scale, heads_per_group);
            if (ret != 1)
                return ret;
        }

        // A small prefill takes less time in the fused kernel than casting four tensors.
        if (!mask && query.h >= 96 && key.h >= 96 && query.w >= 64 && value.w >= 64
                && (size_t)query.h * query.c * key.h >= 256u * 1024u)
        {
            const int cublas_ret = sdpa_cuda_launch_cublas_attention(
                stream, query, key, value, output_blobs[0], actual_scale, heads_per_group, workspace, cmd, opt.use_bf16_storage);
            if (cublas_ret == 0)
                sdpa_algorithm = "cublas";
            if (cublas_ret != 1)
                return cublas_ret;
        }
        int ret = opt.use_bf16_storage
                ? sdpa_cuda_launch_storage<SDPABFloat>(stream, query, key, value, mask, output_blobs[0], actual_scale, heads_per_group, workspace)
                : sdpa_cuda_launch_storage<__half>(stream, query, key, value, mask, output_blobs[0], actual_scale, heads_per_group, workspace);
        return ret == 1 ? -100 : ret;
    }
    if (query.h == 1)
    {
        const int decode_ret = sdpa_cuda_launch_split_attention<float, float>(
            stream, query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c, workspace);
        if (decode_ret != 1)
            return decode_ret;
    }
    if (mask || (query.h <= 128 && key.h <= 128))
    {
        const int short_ret = sdpa_cuda_launch_short_fp32(stream, query, key, value, mask, output_blobs[0], actual_scale);
        if (short_ret != 1)
            return short_ret;
    }
    // Extend the fused path only while each head has a short reduction
    // and the query grid is small enough to favor a single launch.
    const bool compact = query.w == 64 && value.w == 64 && (size_t)query.h * query.c <= 2048;
    const int tile_limit = compact ? 128 : 64;
    const bool short_prefill = query.h % 16 == 0 && query.h <= tile_limit && key.h <= tile_limit
                               && query.w <= 128 && value.w <= 128;
    const bool use_blas = mask ? query.h >= 16 && key.h >= 64 && key.h <= 1024 && !(compact && key.h <= tile_limit)
                               : !short_prefill && query.h >= 48 && key.h >= 48;
    if (use_blas && query.w >= 64 && value.w >= 64)
    {
        if (!mask)
        {
            const int fused_ret = sdpa_cuda_launch_fused_fp32(stream, query, key, value, output_blobs[0], actual_scale);
            if (fused_ret != 1)
                return fused_ret;
        }
        const int cublas_ret = sdpa_cuda_launch_cublas_attention(
            stream, query, key, value, output_blobs[0], actual_scale, query.c / cur_key.c, workspace, cmd, false, mask);
        if (cublas_ret == 0)
            sdpa_algorithm = mask ? "cublas_mask" : "cublas";
        if (cublas_ret != 1)
            return cublas_ret;
    }
    if (query.h >= 16 && query.h % 16 == 0)
    {
        const int tiled16_ret = sdpa_cuda_launch_tiled16_attention(
            stream, query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c);
        if (tiled16_ret != 1)
            return tiled16_ret;
    }
    const int tiled_ret = sdpa_cuda_launch_tiled_attention(
        stream, query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c);
    if (tiled_ret != 1)
        return tiled_ret;
    return sdpa_cuda_launch_attention(stream, query, key, value, mask, output_blobs[0], actual_scale, query.c / cur_key.c);
}

} // namespace ncnn

#endif // NCNN_CUDA
