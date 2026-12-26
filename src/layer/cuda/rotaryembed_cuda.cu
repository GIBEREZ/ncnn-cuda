// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rotaryembed_cuda.h"

#if NCNN_CUDA

#include <climits>

#include <cuda_fp16.h>
#include <stdint.h>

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

template<bool bf16>
static __device__ float2 rotary_unpack2(ushort2 v)
{
    return make_float2(rotary_load<bf16>(&v, 0, true), rotary_load<bf16>(&v, 1, true));
}

// Each thread rotates two neighbouring pairs in each of two heads. The heads
// share the table lookups and conversions, including both halves of a 2D cache.
template<bool bf16, bool separate_halves>
static __global__ void rotaryembed_two_heads_kernel(const ushort2* input, const ushort2* cosine, const ushort2* sine,
                                                    ushort2* output, int tokens, int heads, int input_step, int output_step)
{
    const int token = blockIdx.x * blockDim.y + threadIdx.y;
    if (token >= tokens)
        return;

    // Offsets and channel strides are in ushort2 units.
    const int half_vectors = blockDim.x;
    const int offset = token * (2 * half_vectors) + threadIdx.x;
    const int index = separate_halves ? offset : token * half_vectors + threadIdx.x;
    const float2 c0 = rotary_unpack2<bf16>(cosine[index]);
    const float2 s0 = rotary_unpack2<bf16>(sine[index]);
    const float2 c1 = separate_halves ? rotary_unpack2<bf16>(cosine[index + half_vectors]) : c0;
    const float2 s1 = separate_halves ? rotary_unpack2<bf16>(sine[index + half_vectors]) : s0;

#pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        const int head = blockIdx.y * 2 + i;
        if (i == 1 && head >= heads)
            return;

        const int src = head * input_step + offset;
        const float2 a = rotary_unpack2<bf16>(input[src]);
        const float2 b = rotary_unpack2<bf16>(input[src + half_vectors]);
        ushort2 y0, y1;
        rotary_store<bf16>(&y0, 0, true, __fmul_rn(a.x, c0.x) - __fmul_rn(b.x, s0.x));
        rotary_store<bf16>(&y0, 1, true, __fmul_rn(a.y, c0.y) - __fmul_rn(b.y, s0.y));
        rotary_store<bf16>(&y1, 0, true, __fmul_rn(a.x, s1.x) + __fmul_rn(b.x, c1.x));
        rotary_store<bf16>(&y1, 1, true, __fmul_rn(a.y, s1.y) + __fmul_rn(b.y, c1.y));
        const int dst = head * output_step + offset;
        output[dst] = y0;
        output[dst + half_vectors] = y1;
    }
}

template<bool bf16, bool half_arithmetic>
static __global__ void rotaryembed_storage_kernel(const void* input, const void* cosine, const void* sine, void* output,
                                                   int width, int height, int heads, size_t cstep, size_t output_cstep, int cos_w, int sin_w,
                                                   bool narrow, bool narrow_cos, bool narrow_sin, bool interleaved)
{
    int half_width = width / 2;
    int pair = blockIdx.y * blockDim.x + threadIdx.x;
    int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (pair >= half_width || row >= height * heads)
        return;
    int head = row / height;
    int y = row % height;
    const size_t offset = (size_t)y * width + (interleaved ? 2 * pair : pair);
    const int delta = interleaved ? 1 : half_width;
    const size_t a = head * cstep + offset;
    const size_t b = a + delta;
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
    const size_t dst = head * output_cstep + offset;
    rotary_store<bf16>(output, dst, narrow, y0);
    rotary_store<bf16>(output, dst + delta, narrow, y1);
}

static __device__ ushort4 rotary_load4(const unsigned short* ptr, bool vectorized)
{
    if (vectorized)
        return *reinterpret_cast<const ushort4*>(ptr);
    return make_ushort4(ptr[0], ptr[1], ptr[2], ptr[3]);
}

template<bool bf16, bool half_arithmetic>
static __global__ void rotaryembed_rmsnorm_kernel(const unsigned short* input, const float4* gamma, float eps,
                                                  const unsigned short* cosine, const unsigned short* sine, ushort4* output,
                                                  int heads, int tokens, size_t cstep, int rotary_vectors, bool vectorized)
{
    // A warp owns one head of one token, including the unrotated suffix.
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= heads * tokens)
        return;

    const int lane = threadIdx.x;
    const int token = row / heads;
    const int head = row % heads;
    const ushort4 x = rotary_load4(input + token * cstep + head * 128 + lane * 4, vectorized);
    const float4 g = gamma[lane];
    const float weights[4] = {g.x, g.y, g.z, g.w};
    float values[4];
    float sums[4];

    // Match RMSNorm's 128-thread tree: offsets 16,8,4,2,1 within each
    // 32-element group, then combine groups (0+2) and (1+3).
#pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        values[i] = rotary_load<bf16>(&x, i, true);
        float s = values[i] * values[i];
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1)
            s += __shfl_down_sync(0xffffffff, s, offset);
        sums[i] = s;
    }
    float sum = (sums[0] + sums[2]) + (sums[1] + sums[3]);
    sum += __shfl_down_sync(0xffffffff, sum, 16);
    sum += __shfl_down_sync(0xffffffff, sum, 8);
    const float scale = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / 128.f + eps);

    // Preserve the storage rounding at the original RMSNorm output.
    ushort4 y;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        rotary_store<bf16>(&y, i, true, __fmul_rn(__fmul_rn(values[i], scale), weights[i]));

    const unsigned mask = __ballot_sync(0xffffffff, lane < rotary_vectors);
    if (lane < rotary_vectors)
    {
        const bool first = lane < rotary_vectors / 2;
        const int partner = lane + (first ? rotary_vectors / 2 : -rotary_vectors / 2);
        const int index = (token * rotary_vectors + lane) * 4;
        const ushort4 c = rotary_load4(cosine + index, vectorized);
        const ushort4 s = rotary_load4(sine + index, vectorized);
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const float a = rotary_load<bf16>(&y, i, true);
            const float b = __shfl_sync(mask, a, partner);
            const float cos_val = rotary_load<bf16>(&c, i, true);
            const float sin_val = rotary_load<bf16>(&s, i, true);
            float v;
            if (half_arithmetic)
            {
                const __half ac = __hmul_rn(__float2half(a), __float2half(cos_val));
                const __half bs = __hmul_rn(__float2half(b), __float2half(sin_val));
                v = __half2float(first ? __hsub(ac, bs) : __hadd(bs, ac));
            }
            else
            {
                const float ac = __fmul_rn(a, cos_val);
                const float bs = __fmul_rn(b, sin_val);
                v = first ? ac - bs : bs + ac;
            }
            rotary_store<bf16>(&y, i, true, v);
        }
    }
    output[(head * tokens + token) * 32 + lane] = y;
}

int rotaryembed_rmsnorm_cuda(const CudaMat& input_blob, const CudaMat& gamma, float eps, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    // Non-owning views may start partway through an allocation.
    const auto aligned = [](const CudaMat& m) { return m.refcount || (uintptr_t)m.gpu_data % alignof(ushort4) == 0; };
    const bool vectorized = aligned(input_blob) && aligned(cos_cache) && aligned(sin_cache) && input_blob.cstep % 4 == 0;
    const dim3 threads_per_block(32, 4);
    const int blocks_per_grid = (input_blob.h * input_blob.c + threads_per_block.y - 1) / threads_per_block.y;
    auto kernel = opt.use_bf16_storage ? rotaryembed_rmsnorm_kernel<true, false>
                : opt.use_fp16_arithmetic ? rotaryembed_rmsnorm_kernel<false, true>
                                          : rotaryembed_rmsnorm_kernel<false, false>;
    kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const unsigned short*>(input_blob.gpu_data),
                                                  static_cast<const float4*>(gamma.gpu_data), eps,
                                                  static_cast<const unsigned short*>(cos_cache.gpu_data),
                                                  static_cast<const unsigned short*>(sin_cache.gpu_data),
                                                  static_cast<ushort4*>(output_blob.gpu_data),
                                                  input_blob.h, input_blob.c, input_blob.cstep, cos_cache.w / 4, vectorized);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  rmsnorm_permute launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

int rotaryembed_cuda(const CudaMat& input_blob, const CudaMat& cos_cache, const CudaMat& sin_cache, CudaMat& output_blob, int interleaved, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    const int embed_dim = input_blob.w;
    const int seqlen = input_blob.h;
    const int num_heads = input_blob.c;
    if (embed_dim <= 0 || seqlen <= 0 || num_heads <= 0 || (embed_dim & 1)
        || (input_blob.dims == 4 && input_blob.d != 1))
        return -1;

    const int half = embed_dim >> 1;
    const int sin_columns = !interleaved && cos_cache.w == embed_dim ? embed_dim : half;
    if (cos_cache.w < half || sin_cache.w < sin_columns)
        return -1;
    if (cos_cache.h < seqlen || sin_cache.h < seqlen)
        return -1;
    if (input_blob.cstep > (size_t)INT_MAX / num_heads || output_blob.cstep > (size_t)INT_MAX / num_heads)
        return -1;

    const int rows = seqlen * num_heads;
    const float* input = static_cast<const float*>(input_blob.gpu_data);
    const float* cos_ptr = static_cast<const float*>(cos_cache.gpu_data);
    const float* sin_ptr = static_cast<const float*>(sin_cache.gpu_data);
    float* output = static_cast<float*>(output_blob.gpu_data);
    const int cache_w = cos_cache.w;

    // Eight tokens per block. Multiples of 16 fill whole warps, and 2048
    // token/head rows provide at least 128 blocks after grouping heads.
    if (!interleaved && rows >= 2048 && seqlen >= 64 && num_heads >= 2 && num_heads <= 2 * 65535
        && embed_dim >= 32 && embed_dim <= 128 && embed_dim % 16 == 0
        && input_blob.elemsize == 2u && cos_cache.elemsize == 2u && sin_cache.elemsize == 2u
        && (opt.use_bf16_storage || !opt.use_fp16_arithmetic)
        && (cache_w == half || cache_w == embed_dim) && sin_cache.w == cache_w
        && (input_blob.cstep | output_blob.cstep) % 2 == 0
        && (((uintptr_t)input | (uintptr_t)cos_ptr | (uintptr_t)sin_ptr | (uintptr_t)output) % alignof(ushort2)) == 0)
    {
        const dim3 threads_per_block(embed_dim / 4, 8);
        const dim3 blocks_per_grid((seqlen + 7) / 8, (num_heads + 1) / 2);
        const bool full = cache_w == embed_dim;
        auto kernel = opt.use_bf16_storage
                          ? (full ? rotaryembed_two_heads_kernel<true, true> : rotaryembed_two_heads_kernel<true, false>)
                          : (full ? rotaryembed_two_heads_kernel<false, true> : rotaryembed_two_heads_kernel<false, false>);
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const ushort2*>(input_blob.gpu_data),
                                                       static_cast<const ushort2*>(cos_cache.gpu_data),
                                                       static_cast<const ushort2*>(sin_cache.gpu_data),
                                                       static_cast<ushort2*>(output_blob.gpu_data),
                                                       seqlen, num_heads, (int)(input_blob.cstep / 2), (int)(output_blob.cstep / 2));
    }
    else if (input_blob.elemsize == 2u || cos_cache.elemsize == 2u || sin_cache.elemsize == 2u || sin_cache.w != cache_w
        || input_blob.cstep != output_blob.cstep)
    {
        const dim3 block = rotaryembed_block(half);
        const dim3 grid((rows + block.y - 1) / block.y, (half + block.x - 1) / block.x);
        auto kernel = opt.use_bf16_storage ? rotaryembed_storage_kernel<true, false>
                    : opt.use_fp16_arithmetic && input_blob.elemsize == 2u ? rotaryembed_storage_kernel<false, true>
                                                                           : rotaryembed_storage_kernel<false, false>;
        kernel<<<grid, block, 0, stream>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, input_blob.cstep, output_blob.cstep, cache_w, sin_cache.w,
                                input_blob.elemsize == 2u, cos_cache.elemsize == 2u, sin_cache.elemsize == 2u, interleaved != 0);
    }
    else if (interleaved)
    {
        const dim3 block = rotaryembed_block(half);
        const dim3 grid((rows + block.y - 1) / block.y, (half + block.x - 1) / block.x);
        rotaryembed_interleaved_kernel<<<grid, block, 0, stream>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, (int)input_blob.cstep, cache_w);
    }
    else if (half % 4 == 0 && cache_w % 4 == 0 && input_blob.cstep % 4 == 0
             && (((uintptr_t)input | (uintptr_t)cos_ptr | (uintptr_t)sin_ptr | (uintptr_t)output) % alignof(float4)) == 0)
    {
        const int pair_vectors = half / 4;
        const dim3 block = rotaryembed_block(pair_vectors);
        const dim3 grid((rows + block.y - 1) / block.y, (pair_vectors + block.x - 1) / block.x);
        const bool separate_halves = cache_w == embed_dim;
        rotaryembed_half_vec4_kernel<<<grid, block, 0, stream>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, (int)input_blob.cstep, cache_w, separate_halves);
    }
    else
    {
        const dim3 block = rotaryembed_block(half);
        const dim3 grid((rows + block.y - 1) / block.y, (half + block.x - 1) / block.x);
        const bool separate_halves = cache_w == embed_dim;
        rotaryembed_half_kernel<<<grid, block, 0, stream>>>(input, cos_ptr, sin_ptr, output, embed_dim, seqlen, num_heads, (int)input_blob.cstep, cache_w, separate_halves);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA RotaryEmbed forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
