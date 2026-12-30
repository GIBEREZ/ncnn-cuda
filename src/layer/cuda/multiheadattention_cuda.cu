// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "multiheadattention_cuda.h"

#if NCNN_CUDA

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>

namespace ncnn {

    struct MhaBFloat
    {
        unsigned short bits;

        __device__ operator float() const { return __uint_as_float((unsigned int)bits << 16); }
        __device__ void operator=(float value) { bits = (__float_as_uint(value) + 0x8000u) >> 16; }
    };

    // Q/K/V split the projected row into heads. The output projection reads
    // the separate heads directly, including any channel alignment padding.
    template<class Input, class Output, bool merge>
    static __global__ void multiheadattention_kernel(const Input* input, Output* output, const float* weight, const float* bias,
                                                     int rows, int cols, int depth, int head_width, size_t head_stride, float scale)
    {
        __shared__ float x[16][16];
        __shared__ float w[16][17];
        const int tx = threadIdx.x;
        const int ty = threadIdx.y;
        const int row = blockIdx.y * 16 + ty;
        const int col = blockIdx.x * 16 + tx;
        const int weight_row = blockIdx.x * 16 + ty;
        float sum = col < cols ? bias[col] : 0.f;
        for (int base = 0; base < depth; base += 16)
        {
            const int k = base + tx;
            size_t offset = (size_t)row * depth + k;
            if (merge)
                offset = (size_t)(k / head_width) * head_stride + (size_t)row * head_width + k % head_width;
            x[ty][tx] = row < rows && k < depth ? (float)input[offset] : 0.f;
            w[ty][tx] = weight_row < cols && k < depth ? weight[(size_t)weight_row * depth + k] : 0.f;
            __syncthreads();
            #pragma unroll
            for (int i = 0; i < 16; i++)
                sum = fmaf(x[ty][i], w[tx][i], sum);
            __syncthreads();
        }
        if (row >= rows || col >= cols)
            return;
        const size_t dst = merge ? (size_t)row * cols + col
                                 : (size_t)(col / head_width) * head_stride + (size_t)row * head_width + col % head_width;
        output[dst] = sum * scale;
    }

    // Contiguous 16- or 32-column tiles never straddle a head. Q, K and V may
    // have different row counts, input widths and allocation addresses.
    struct MhaProjection
    {
        const void* input;
        void* output;
        const float* weight;
        const float* bias;
        int rows;
        int depth;
        int head_width;
        size_t head_stride;
        float scale;
    };

    static MhaProjection projection(const CudaMat& src, CudaMat& dst, const CudaMat& weight, const CudaMat& bias, float scale)
    {
        const CudaMat& heads = src.dims == 3 ? src : dst;
        return {src.gpu_data, dst.gpu_data, static_cast<const float*>(weight.gpu_data), static_cast<const float*>(bias.gpu_data),
                src.h, src.w * src.c, heads.w, heads.cstep, scale};
    }

    template<typename T, int N>
    struct alignas(N * sizeof(T)) MhaPack
    {
        T values[N];
    };

    template<class Input, class Output, bool merge, int Tile, int Groups = 1>
    static __global__ void multiheadattention_tile_kernel(MhaProjection q, MhaProjection k, MhaProjection v,
                                                          int q_tiles, int kv_tiles)
    {
        // Larger grids reuse each input tile across adjacent output tiles.
        // Four adjacent lanes read one 16-element segment. The two padding
        // columns separate their transposed stores into disjoint shared banks.
        // Alternate two buffers so that the next writes can overlap
        // the current reads. One block barrier per K tile suffices.
        __shared__ __align__(8) float a[2][16][Tile + 2];
        __shared__ __align__(8) float b[2][16][Tile * Groups + 2];
        int tile = blockIdx.y;
        MhaProjection p = q;
        if (!merge && tile >= q_tiles)
        {
            tile -= q_tiles;
            p = tile < kv_tiles ? k : v;
            if (tile >= kv_tiles)
                tile -= kv_tiles;
        }

        const int row = tile * Tile;
        const int col = blockIdx.x * Tile * Groups;
        const int x = (threadIdx.x % (Tile / 2)) * 2;
        const int y = (threadIdx.x / (Tile / 2)) * 2;
        const int line = threadIdx.x / 4;
        const int first = (threadIdx.x % 4) * 4;
        // Repeat a valid load in the last tile. No unused row is written.
        const int src_row = row + line < p.rows ? row + line : row;
        const int pitch = merge ? p.head_width : p.depth;
        const Input* src = static_cast<const Input*>(p.input) + (size_t)src_row * pitch + first;
        const float* w = p.weight + (size_t)(col + line) * p.depth + first;
        MhaPack<Input, 4> data = *reinterpret_cast<const MhaPack<Input, 4>*>(src);
        float4 weights[Groups];
        float2 sums[Groups][Tile / 8];
        #pragma unroll
        for (int g = 0; g < Groups; ++g)
        {
            weights[g] = *reinterpret_cast<const float4*>(w + (size_t)g * Tile * p.depth);
            const float2 bias = *reinterpret_cast<const float2*>(p.bias + col + g * Tile + x);
            #pragma unroll
            for (int i = 0; i < Tile / 8; i++)
                sums[g][i] = bias;
        }
        int next_head = p.head_width;
        int stage = 0;
        for (int base = 0; base < p.depth; base += 16)
        {
            #pragma unroll
            for (int i = 0; i < 4; i++)
                a[stage][first + i][line] = (float)data.values[i];
            #pragma unroll
            for (int g = 0; g < Groups; ++g)
            {
                b[stage][first][line + g * Tile] = weights[g].x;
                b[stage][first + 1][line + g * Tile] = weights[g].y;
                b[stage][first + 2][line + g * Tile] = weights[g].z;
                b[stage][first + 3][line + g * Tile] = weights[g].w;
            }

            // Prefetch during the current tile's FMAs. On merge, advance
            // to the same token of the next head, skipping channel padding.
            if (base + 16 < p.depth)
            {
                src += 16;
                if (merge && base + 16 == next_head)
                {
                    src += p.head_stride - p.head_width;
                    next_head += p.head_width;
                }
                data = *reinterpret_cast<const MhaPack<Input, 4>*>(src);
                #pragma unroll
                for (int g = 0; g < Groups; ++g)
                    weights[g] = *reinterpret_cast<const float4*>(w + (size_t)g * Tile * p.depth + base + 16);
            }
            __syncthreads();

            // A thread owns two consecutive columns and one or two pairs of
            // rows. All shared row strides and pair offsets are even.
            #pragma unroll
            for (int t = 0; t < 16; t++)
            {
                #pragma unroll
                for (int g = 0; g < Groups; ++g)
                {
                    const float2 coeff = *reinterpret_cast<const float2*>(&b[stage][t][x + g * Tile]);
                    #pragma unroll
                    for (int i = 0; i < Tile / 16; i++)
                    {
                        const float2 value = *reinterpret_cast<const float2*>(&a[stage][t][y + 16 * i]);
                        sums[g][2 * i].x = fmaf(value.x, coeff.x, sums[g][2 * i].x);
                        sums[g][2 * i].y = fmaf(value.x, coeff.y, sums[g][2 * i].y);
                        sums[g][2 * i + 1].x = fmaf(value.y, coeff.x, sums[g][2 * i + 1].x);
                        sums[g][2 * i + 1].y = fmaf(value.y, coeff.y, sums[g][2 * i + 1].y);
                    }
                }
            }
            stage ^= 1;
        }

        const int out_pitch = merge ? gridDim.x * Tile * Groups : p.head_width;
        const size_t off = merge ? col : (size_t)(col / p.head_width) * p.head_stride + col % p.head_width;
        Output* dst = static_cast<Output*>(p.output) + off + x;
        #pragma unroll
        for (int i = 0; i < Tile / 8; i++)
        {
            const int r = row + y + (i & 1) + 16 * (i / 2);
            if (r < p.rows)
            {
                #pragma unroll
                for (int g = 0; g < Groups; ++g)
                {
                    MhaPack<Output, 2> pair;
                    pair.values[0] = sums[g][i].x * p.scale;
                    pair.values[1] = sums[g][i].y * p.scale;
                    *reinterpret_cast<MhaPack<Output, 2>*>(dst + (size_t)r * out_pitch + g * Tile) = pair;
                }
            }
        }
    }

    // One warp per query. Share all K/V rows across eight queries, keeping
    // the four 32-key score fragments in registers until normalization.
    template<typename Mask>
    static __global__ void multiheadattention_context_kernel(const float* __restrict__ query, const float* __restrict__ key,
                                                             const float* __restrict__ value, const Mask* __restrict__ mask,
                                                             float* __restrict__ output, int rows, int keys,
                                                             size_t qstep, size_t kstep, size_t vstep, size_t outstep,
                                                             int mask_width, size_t mask_step)
    {
        __shared__ float4 k_tile[128][9];
        __shared__ float4 v_tile[128][8];
        // Give the four simultaneous probability broadcasts distinct banks.
        __shared__ float probabilities[8][4][33];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int row = blockIdx.x * 8 + warp;
        const size_t head = blockIdx.y;
        const float4* k = reinterpret_cast<const float4*>(key + head * kstep);
        const float4* v = reinterpret_cast<const float4*>(value + head * vstep);
        // Every projected row contains eight aligned vectors. The ninth K
        // vector separates the banks of successive rows for the dot products.
        const int vec = lane & 7;
        #pragma unroll
        for (int j = threadIdx.x / 8; j < 128; j += 32)
        {
            k_tile[j][vec] = j < keys ? k[j * 8 + vec] : float4{};
            v_tile[j][vec] = j < keys ? v[j * 8 + vec] : float4{};
        }
        __syncthreads();
        if (row >= rows)
            return;

        const float q = query[head * qstep + (size_t)row * 32 + lane];
        float score[4] = {};
        #pragma unroll
        for (int d = 0; d < 8; d++)
        {
            const float x = __shfl_sync(0xffffffffu, q, d * 4);
            const float y = __shfl_sync(0xffffffffu, q, d * 4 + 1);
            const float z = __shfl_sync(0xffffffffu, q, d * 4 + 2);
            const float w = __shfl_sync(0xffffffffu, q, d * 4 + 3);
            #pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const float4 coeff = k_tile[i * 32 + lane][d];
                score[i] = fmaf(x, coeff.x, score[i]);
                score[i] = fmaf(y, coeff.y, score[i]);
                score[i] = fmaf(z, coeff.z, score[i]);
                score[i] = fmaf(w, coeff.w, score[i]);
            }
        }
        if (mask)
        {
            const Mask* bias = mask + head * mask_step + (size_t)row * mask_width;
            #pragma unroll
            for (int i = 0; i < 4; i++)
                if (i * 32 + lane < keys)
                    score[i] += (float)bias[i * 32 + lane];
        }

        float maximum = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < 4; i++)
            if (i * 32 + lane < keys)
                maximum = fmaxf(maximum, score[i]);
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, offset));

        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int j = i * 32 + lane;
            const float p = j < keys ? expf(score[i] - maximum) : 0.f;
            probabilities[warp][i][lane] = p;
            sum += p;
        }
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, offset);
        __syncwarp();

        // Eight lanes cover the 32 output channels of one key stripe.
        // Reuse each probability across four channels, then combine the
        // four stripes in the same pairwise order as the scalar reduction.
        float accum[4] = {};
        const int stripe = lane / 8;
        #pragma unroll 4
        for (int j = 0; j < 32; j++)
        {
            const float p = probabilities[warp][stripe][j];
            const float4 val = v_tile[stripe * 32 + j][vec];
            accum[0] = fmaf(p, val.x, accum[0]);
            accum[1] = fmaf(p, val.y, accum[1]);
            accum[2] = fmaf(p, val.z, accum[2]);
            accum[3] = fmaf(p, val.w, accum[3]);
        }
        #pragma unroll
        for (int i = 0; i < 4; i++)
        {
            accum[i] += __shfl_down_sync(0xffffffffu, accum[i], 8);
            accum[i] += __shfl_down_sync(0xffffffffu, accum[i], 16);
            if (lane < 8)
                output[head * outstep + (size_t)row * 32 + lane * 4 + i] = accum[i] / sum;
        }
    }

    static int check_launch(const char* stage)
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  %s kernel launch failed  %s", stage, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<bool maximum>
    static __device__ __forceinline__ float reduce_block(float value)
    {
        __shared__ float partial[32];
        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x / 32;
        #pragma unroll
        for (int d = 16; d; d /= 2)
        {
            const float pair = __shfl_xor_sync(0xffffffffu, value, d);
            value = maximum ? fmaxf(value, pair) : value + pair;
        }
        if (lane == 0)
            partial[warp] = value;
        __syncthreads();
        value = lane < blockDim.x / 32 ? partial[lane] : maximum ? -FLT_MAX : 0.f;
        #pragma unroll
        for (int d = 16; d; d /= 2)
        {
            const float pair = __shfl_xor_sync(0xffffffffu, value, d);
            value = maximum ? fmaxf(value, pair) : value + pair;
        }
        __syncthreads();
        return value;
    }

    static __device__ __forceinline__ signed char quantize(float value)
    {
        return (signed char)roundf(fminf(127.f, fmaxf(-127.f, value)));
    }

    // Four warps evaluate two query rows each. Reuse each 32-key tile
    // across the eight rows, retaining their scores until normalization.
    template<int Tiles>
    static __global__ void multiheadattention_prefill64_kernel(const float* __restrict__ query,
                                                               const float* __restrict__ key,
                                                               const float* __restrict__ value,
                                                               float* __restrict__ output,
                                                               int rows, int keys, size_t qstep, size_t kstep,
                                                               size_t vstep, size_t outstep)
    {
        __shared__ float4 q_tile[8][16];
        __shared__ float4 k_tile[32][17];
        __shared__ float prob[8][Tiles * 32];
        const int lane = threadIdx.x % 32;
        const int warp = threadIdx.x / 32;
        const int first = blockIdx.x * 8;
        const size_t head = blockIdx.y;
        const int pos = threadIdx.x / 16;
        const int col = threadIdx.x % 16;
        const float4* q = reinterpret_cast<const float4*>(query + head * qstep);
        const float4* k = reinterpret_cast<const float4*>(key + head * kstep);
        const float2* v = reinterpret_cast<const float2*>(value + head * vstep);
        float2* dst = reinterpret_cast<float2*>(output + head * outstep);
        q_tile[pos][col] = first + pos < rows ? q[(first + pos) * 16 + col] : float4{};

        float2 score[Tiles];
        #pragma unroll
        for (int tile = 0; tile < Tiles; ++tile)
        {
            // The seventeenth vector avoids a shared bank conflict when
            // adjacent lanes read the same dimension in different rows.
            #pragma unroll
            for (int j = pos; j < 32; j += 8)
            {
                const int index = tile * 32 + j;
                k_tile[j][col] = index < keys ? k[index * 16 + col] : float4{};
            }
            __syncthreads();

            float2 sum = {};
            #pragma unroll
            for (int d = 0; d < 16; ++d)
            {
                const float4 key4 = k_tile[lane][d];
                const float4 a = q_tile[warp * 2][d];
                const float4 b = q_tile[warp * 2 + 1][d];
                sum.x = fmaf(a.x, key4.x, sum.x);
                sum.y = fmaf(b.x, key4.x, sum.y);
                sum.x = fmaf(a.y, key4.y, sum.x);
                sum.y = fmaf(b.y, key4.y, sum.y);
                sum.x = fmaf(a.z, key4.z, sum.x);
                sum.y = fmaf(b.z, key4.z, sum.y);
                sum.x = fmaf(a.w, key4.w, sum.x);
                sum.y = fmaf(b.w, key4.w, sum.y);
            }
            score[tile] = sum;
            __syncthreads();
        }

        const int row = first + warp * 2;
        if (row >= rows)
            return;
        float2 maximum = {-FLT_MAX, -FLT_MAX};
        #pragma unroll
        for (int i = 0; i < Tiles; ++i)
        {
            if (i * 32 + lane < keys)
            {
                maximum.x = fmaxf(maximum.x, score[i].x);
                maximum.y = fmaxf(maximum.y, score[i].y);
            }
        }
        #pragma unroll
        for (int d = 16; d; d /= 2)
        {
            maximum.x = fmaxf(maximum.x, __shfl_xor_sync(0xffffffffu, maximum.x, d));
            maximum.y = fmaxf(maximum.y, __shfl_xor_sync(0xffffffffu, maximum.y, d));
        }
        float2 total = {};
        #pragma unroll
        for (int i = 0; i < Tiles; ++i)
        {
            const int j = i * 32 + lane;
            const float a = j < keys ? expf(score[i].x - maximum.x) : 0.f;
            const float b = j < keys ? expf(score[i].y - maximum.y) : 0.f;
            prob[warp * 2][j] = a;
            prob[warp * 2 + 1][j] = b;
            total.x += a;
            total.y += b;
        }
        #pragma unroll
        for (int d = 16; d; d /= 2)
        {
            total.x += __shfl_xor_sync(0xffffffffu, total.x, d);
            total.y += __shfl_xor_sync(0xffffffffu, total.y, d);
        }
        __syncwarp();

        // Each value pair serves both queries. Adjacent lanes cover all
        // 64 channels, and the final partial row group has no extra stores.
        float4 result = {};
        #pragma unroll 8
        for (int j = 0; j < keys; ++j)
        {
            const float2 val = v[j * 32 + lane];
            const float a = prob[warp * 2][j];
            const float b = prob[warp * 2 + 1][j];
            result.x = fmaf(val.x, a, result.x);
            result.y = fmaf(val.y, a, result.y);
            result.z = fmaf(val.x, b, result.z);
            result.w = fmaf(val.y, b, result.w);
        }
        dst[row * 32 + lane] = make_float2(result.x / total.x, result.y / total.x);
        if (row + 1 < rows)
            dst[(row + 1) * 32 + lane] = make_float2(result.z / total.y, result.w / total.y);
    }

    // Dense prefill operates on the already-scaled FP32 projections. Scores
    // are column-major [keys, queries] per head, including the padded pitch.
    // Keep the whole valid softmax row in registers between reductions.
    template<class Mask, int Items>
    static __global__ void multiheadattention_softmax_kernel(float* scores, int pitch, int keys, int rows,
                                                             const Mask* mask, int mask_width, size_t mask_step)
    {
        const int index = blockIdx.x;
        float* row = scores + (size_t)index * pitch;
        if (mask)
            mask += (index / rows) * mask_step + (size_t)(index % rows) * mask_width;

        float values[Items];
        float maximum = -FLT_MAX;
        #pragma unroll
        for (int i = 0; i < Items; ++i)
        {
            const int j = threadIdx.x + i * blockDim.x;
            const float x = j < keys ? row[j] + (mask ? (float)mask[j] : 0.f) : -FLT_MAX;
            values[i] = x;
            maximum = fmaxf(maximum, x);
        }
        maximum = reduce_block<true>(maximum);

        float total = 0.f;
        #pragma unroll
        for (int i = 0; i < Items; ++i)
        {
            const int j = threadIdx.x + i * blockDim.x;
            values[i] = j < keys ? expf(values[i] - maximum) : 0.f;
            total += values[i];
        }
        const float inverse = 1.f / reduce_block<false>(total);
        #pragma unroll
        for (int i = 0; i < Items; ++i)
        {
            const int j = threadIdx.x + i * blockDim.x;
            if (j < keys)
                row[j] = values[i] * inverse;
        }
    }

    static int dense_context(const std::vector<CudaMat>& projected, CudaMat& output, CudaAllocator* allocator,
                             cudaStream_t stream, CudaCompute& cmd, const Option& opt)
    {
        const CudaMat& q = projected[0];
        const CudaMat& k = projected[1];
        const CudaMat& v = projected[2];
        const CudaMat* mask = projected.size() == 4 ? &projected[3] : nullptr;
        const int pitch = (k.h + 7) / 8 * 8;
        const int head_stride = pitch * q.h;
        CudaMat buffer(head_stride, q.c, (size_t)4u, allocator);
        if (buffer.empty())
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  score allocation failed");
            return -100;
        }
        float* scores = static_cast<float*>(buffer.gpu_data);

        // The command owns both handle and stream. The pedantic handle
        // excludes TF32 and is also prepared for NCNN graph capture.
        cublasHandle_t handle = nullptr;
        int ret = cmd.get_cublas_handle(handle, CUBLAS_PEDANTIC_MATH);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  get_cublas_handle returned %d", ret);
            return ret;
        }
        const float one = 1.f;
        const float zero = 0.f;
        cublasStatus_t status = cublasSgemmStridedBatched(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, k.h, q.h, q.w, &one,
            static_cast<const float*>(k.gpu_data), k.w, k.cstep,
            static_cast<const float*>(q.gpu_data), q.w, q.cstep,
            &zero, scores, pitch, head_stride, q.c);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  QK GEMM returned %d", (int)status);
            return -1;
        }

        const int blocks_per_grid = q.h * q.c;
        const int threads_per_block = k.h <= 256 ? 64 : k.h <= 512 ? 128 : 256;
        const auto launch = [&](auto data) {
            using Mask = decltype(data);
            auto kernel = k.h <= 1024 ? multiheadattention_softmax_kernel<Mask, 4> : multiheadattention_softmax_kernel<Mask, 16>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                scores, pitch, k.h, q.h, mask ? static_cast<const Mask*>(mask->gpu_data) : nullptr,
                mask ? mask->w : 0, mask && mask->c > 1 ? mask->cstep : 0);
        };
        if (!mask || mask->elemsize == 4u)
            launch(float{});
        else if (opt.use_bf16_storage)
            launch(MhaBFloat{});
        else
            launch(__half{});
        ret = check_launch("dense softmax");
        if (ret)
            return ret;

        status = cublasSgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, q.w, q.h, k.h, &one,
            static_cast<const float*>(v.gpu_data), v.w, v.cstep,
            scores, pitch, head_stride, &zero, static_cast<float*>(output.gpu_data), output.w, output.cstep, q.c);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  PV GEMM returned %d", (int)status);
            return -1;
        }
        return 0;
    }

    struct MhaBytes
    {
        signed char* data;
        float* scales;
    };

    struct MhaQuantized
    {
        CudaMat data;
        CudaMat scales;

        MhaBytes view() const
        {
            return {static_cast<signed char*>(data.gpu_data), static_cast<float*>(scales.gpu_data)};
        }
    };

    static __device__ __forceinline__ float read_input(const float* src, int row, int col, int depth,
                                                        int head_width, size_t step)
    {
        if (head_width == 0)
            return src[(size_t)row * depth + col];
        return src[(size_t)(col / head_width) * step + (size_t)row * head_width + col % head_width];
    }

    // Each group is one tensor, one head, one query row, or a block within a
    // row. The output projection joins the heads before measuring the range.
    static __global__ void multiheadattention_quantize_kernel(const float* input, MhaBytes dst, int rows, int depth,
                                                              int head_width, size_t step, const float* smooth,
                                                              int block_size, int groups)
    {
        const int index = blockIdx.x;
        const int row = index / groups % rows;
        const int plane = index / groups / rows;
        const int first = index % groups * block_size;
        const int count = block_size ? min(block_size, depth - first) : depth;
        const float* src = input + plane * step;
        signed char* bytes = dst.data + (size_t)(index / groups) * depth;
        float maximum = 0.f;
        for (int j = threadIdx.x; j < count; j += blockDim.x)
        {
            const int k = first + j;
            float x = read_input(src, row, k, depth, head_width, step);
            if (smooth)
                x *= smooth[k];
            maximum = fmaxf(maximum, fabsf(x));
        }
        maximum = reduce_block<true>(maximum);
        const float scale = maximum == 0.f ? 1.f : 127.f / maximum;
        // Block W8A8 consumes a multiplier. Classic INT8 uses a divisor.
        if (threadIdx.x == 0)
            dst.scales[index] = block_size ? maximum / 127.f : scale;
        for (int j = threadIdx.x; j < count; j += blockDim.x)
        {
            const int k = first + j;
            float x = read_input(src, row, k, depth, head_width, step);
            if (smooth)
                x *= smooth[k];
            bytes[k] = quantize(x * scale);
        }
    }

    static int quantize_rows(const CudaMat& src, MhaQuantized& dst, bool per_row, bool merge,
                             int block_size, const float* smooth, CudaAllocator* allocator, cudaStream_t stream)
    {
        const int planes = merge ? 1 : src.c;
        const int rows = per_row ? src.h : 1;
        const int depth = src.w * (merge ? src.c : 1) * (per_row ? 1 : src.h);
        const int groups = block_size ? 1 + (depth - 1) / block_size : 1;
        const int blocks_per_grid = rows * planes * groups;
        const int threads_per_block = block_size ? block_size : depth <= 32 ? 32 : 256;
        dst.data.create(depth, rows * planes, (size_t)1u, allocator);
        dst.scales.create(blocks_per_grid, (size_t)4u, allocator);
        if (dst.data.empty() || dst.scales.empty())
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  quantization workspace allocation failed");
            return -100;
        }
        multiheadattention_quantize_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(src.gpu_data), dst.view(), rows, depth, merge ? src.w : 0, src.cstep, smooth, block_size, groups);
        return check_launch("activation quantization");
    }

    static __device__ __forceinline__ int dot_int8(const signed char* a, const signed char* b, int count, bool packed)
    {
        int sum = 0;
#if __CUDA_ARCH__ >= 610
        if (packed)
        {
            for (int i = 0; i < count / 4; ++i)
                sum = __dp4a(reinterpret_cast<const int*>(a)[i], reinterpret_cast<const int*>(b)[i], sum);
            return sum;
        }
#endif
        for (int i = 0; i < count; ++i)
            sum += (int)a[i] * b[i];
        return sum;
    }

    static __device__ __forceinline__ size_t projection_offset(int row, int col, int width, size_t step)
    {
        return (size_t)(col / width) * step + (size_t)row * width + col % width;
    }

    static __global__ void multiheadattention_int8_kernel(MhaBytes src, float* dst, const signed char* weights,
                                                         const float* bias, const float* scales, int rows, int depth,
                                                         int cols, int width, size_t step, int block_size, bool merge,
                                                         bool packed, float alpha)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= rows * cols)
            return;
        const int row = index / cols;
        const int col = index % cols;
        const signed char* a = src.data + (size_t)row * depth;
        const signed char* b = weights + (size_t)col * depth;
        float sum = bias[col];
        if (block_size)
        {
            const int groups = 1 + (depth - 1) / block_size;
            for (int g = 0; g < groups; ++g)
            {
                const int base = g * block_size;
                const int dot = dot_int8(a + base, b + base, min(block_size, depth - base), packed);
                sum += dot * src.scales[row * groups + g] / scales[col * groups + g];
            }
        }
        else
        {
            const int dot = dot_int8(a, b, depth, packed);
            const float descale = 1.f / (src.scales[merge ? row : 0] * scales[merge ? 0 : col]);
            sum += __fmul_rn((float)dot, descale);
        }
        dst[projection_offset(row, col, width, step)] = sum * alpha;
    }

    // Packed weights restart on a byte boundary for every output feature.
    // A W6 field may straddle two bytes, including in a partial last block.
    template<int Bits>
    static __global__ void multiheadattention_weight_kernel(const float* src, float* dst, const unsigned char* weights,
                                                           const float* bias, const float* scales, const float* smooth,
                                                           int rows, int depth, int cols, int width, size_t step,
                                                           int head_width, size_t input_step, int block_size, float alpha)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= rows * cols)
            return;
        const int row = index / cols;
        const int col = index % cols;
        const size_t stride = ((size_t)depth * Bits + 7) / 8;
        const unsigned char* w = weights + col * stride;
        const int groups = 1 + (depth - 1) / block_size;
        float sum = bias[col];
        for (int g = 0; g < groups; ++g)
        {
            const int base = g * block_size;
            const float descale = 1.f / scales[col * groups + g];
            const int count = min(block_size, depth - base);
            for (int i = 0; i < count; ++i)
            {
                const int k = base + i;
                const size_t byte = (size_t)k * Bits / 8;
                const int shift = (k & 7) * Bits % 8;
                unsigned value = w[byte];
                if (shift + Bits > 8)
                    value |= (unsigned)w[byte + 1] << 8;
                const int sign = 1 << (Bits - 1);
                const int field = (value >> shift) & (2 * sign - 1);
                const int q = (field ^ sign) - sign;
                float x = read_input(src, row, k, depth, head_width, input_step);
                if (smooth)
                    x *= smooth[k];
                sum += x * (q * descale);
            }
        }
        dst[projection_offset(row, col, width, step)] = sum * alpha;
    }

    static int project_quantized(const CudaMat& src, CudaMat& dst, const MultiHeadAttentionCudaWeights& model,
                                 int i, float alpha, bool packed, CudaAllocator* allocator, cudaStream_t stream)
    {
        const bool merge = i == 3;
        const int depth = src.w * src.c;
        const int cols = dst.w * dst.c;
        float* out = static_cast<float*>(dst.gpu_data) + (size_t)(dst.h - src.h) * dst.w;
        const float* bias = static_cast<const float*>(model.biases[i].gpu_data);
        const float* scales = static_cast<const float*>(model.scales[i].gpu_data);
        const float* smooth = static_cast<const float*>(model.input_scales[i].gpu_data);
        const int threads_per_block = 128;
        const int blocks_per_grid = 1 + (src.h * cols - 1) / threads_per_block;
        if (model.bits == 8)
        {
            MhaQuantized input;
            const int ret = quantize_rows(src, input, merge || model.block_size, merge, model.block_size, smooth, allocator, stream);
            if (ret)
                return ret;
            multiheadattention_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input.view(), out, static_cast<const signed char*>(model.weights[i].gpu_data), bias, scales,
                src.h, depth, cols, dst.w, dst.cstep, model.block_size, merge, packed && depth % 4 == 0, alpha);
            return check_launch("INT8 projection");
        }

        auto kernel = model.bits == 4 ? multiheadattention_weight_kernel<4> : multiheadattention_weight_kernel<6>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(src.gpu_data), out, static_cast<const unsigned char*>(model.weights[i].gpu_data),
            bias, scales, smooth, src.h, depth, cols, dst.w, dst.cstep, merge ? src.w : 0, src.cstep, model.block_size, alpha);
        return check_launch("packed projection");
    }

    struct MhaAttention
    {
        int rows;
        int keys;
        int width;
        size_t qstep;
        size_t kstep;
        size_t vstep;
        size_t outstep;
        int mask_width;
        size_t mask_step;
    };

    // One CTA owns each head/query pair. Keep its probability row in shared
    // memory when possible, and bound scratch space for long sequences.
    template<class T, class Mask, bool Int8>
    static __global__ void multiheadattention_attention_kernel(const T* query, const T* key, const T* value,
                                                               const Mask* mask, T* dst, MhaAttention p,
                                                               MhaBytes q8, MhaBytes k8, MhaBytes v8, bool packed,
                                                               float* scratch, int count)
    {
        extern __shared__ float scores[];
        float* prob = scratch ? scratch + (size_t)blockIdx.x * p.keys : scores;
        for (unsigned int index = blockIdx.x; index < count; index += gridDim.x)
        {
            const int head = index / p.rows;
            const int row = index % p.rows;
            const T* q = query + head * p.qstep + (size_t)row * p.width;
            const T* k = key + head * p.kstep;
            const T* v = value + head * p.vstep;
            T* out = dst + head * p.outstep + (size_t)row * p.width;
            float qk_descale = 1.f;
            if (Int8)
                qk_descale = 1.f / (q8.scales[index] * k8.scales[head]);

            float maximum = -FLT_MAX;
            for (int j = threadIdx.x; j < p.keys; j += blockDim.x)
            {
                float sum = 0.f;
                if (Int8)
                {
                    const signed char* x = q8.data + (size_t)index * p.width;
                    const signed char* y = k8.data + ((size_t)head * p.keys + j) * p.width;
                    sum = __fmul_rn((float)dot_int8(x, y, p.width, packed), qk_descale);
                }
                else
                {
                    for (int d = 0; d < p.width; ++d)
                        sum += (float)q[d] * (float)k[(size_t)j * p.width + d];
                }
                if (mask)
                    sum += (float)mask[head * p.mask_step + (size_t)row * p.mask_width + j];
                prob[j] = sum;
                maximum = fmaxf(maximum, sum);
            }
            maximum = reduce_block<true>(maximum);

            float total = 0.f;
            for (int j = threadIdx.x; j < p.keys; j += blockDim.x)
            {
                const float e = expf(prob[j] - maximum);
                prob[j] = e;
                total += e;
            }
            total = reduce_block<false>(total);

            // The largest probability is exp(0) / total. Preserve the CPU's
            // normalization and rounding order before the integer PV product.
            float pv_descale = 1.f;
            if (Int8)
            {
                const float scale = 127.f / (1.f / total);
                pv_descale = 1.f / (scale * v8.scales[head]);
                for (int j = threadIdx.x; j < p.keys; j += blockDim.x)
                    prob[j] = (float)quantize((prob[j] / total) * scale);
            }
            else
            {
                for (int j = threadIdx.x; j < p.keys; j += blockDim.x)
                    prob[j] /= total;
            }
            __syncthreads();

            for (int d = threadIdx.x; d < p.width; d += blockDim.x)
            {
                float result = 0.f;
                if (Int8)
                {
                    const signed char* bytes = v8.data + (size_t)head * p.keys * p.width;
                    int sum = 0;
                    for (int j = 0; j < p.keys; ++j)
                        sum += (int)prob[j] * bytes[(size_t)j * p.width + d];
                    result = sum * pv_descale;
                }
                else
                {
                    for (int j = 0; j < p.keys; ++j)
                        result += prob[j] * (float)v[(size_t)j * p.width + d];
                }
                out[d] = result;
            }
            __syncthreads();
        }
    }

    static int attention(const std::vector<CudaMat>& projected, CudaMat& output, bool int8, bool packed,
                         bool bf16, CudaAllocator* allocator, cudaStream_t stream)
    {
        const CudaMat& q = projected[0];
        const CudaMat& k = projected[1];
        const CudaMat& v = projected[2];
        const CudaMat* mask = projected.size() == 4 ? &projected[3] : nullptr;
        const MhaAttention p = {q.h, k.h, q.w, q.cstep, k.cstep, v.cstep, output.cstep,
                                mask ? mask->w : 0, mask && mask->c > 1 ? mask->cstep : 0};
        MhaQuantized quantized[3];
        if (int8)
        {
            for (int i = 0; i < 3; ++i)
            {
                const int ret = quantize_rows(projected[i], quantized[i], i == 0, false, 0, nullptr, allocator, stream);
                if (ret)
                    return ret;
            }
        }
        const int count = q.h * q.c;
        const int threads_per_block = k.h <= 32 ? 32 : 128;
        int blocks_per_grid = count;
        CudaMat scratch;
        if (k.h > 4096)
        {
            const int limit = (1 << 23) / k.h;
            if (blocks_per_grid > limit)
                blocks_per_grid = limit ? limit : 1;
            scratch.create(k.h, blocks_per_grid, (size_t)4u, allocator);
            if (scratch.empty())
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  attention workspace allocation failed");
                return -100;
            }
        }
        const size_t shared_bytes = scratch.empty() ? (size_t)k.h * sizeof(float) : 0;
        const auto launch = [&](auto data, auto mask_type) {
            using T = decltype(data);
            using Mask = decltype(mask_type);
            auto kernel = multiheadattention_attention_kernel<T, Mask, false>;
            if constexpr (sizeof(T) == 4 && sizeof(Mask) == 4)
            {
                if (int8)
                    kernel = multiheadattention_attention_kernel<T, Mask, true>;
            }
            kernel<<<blocks_per_grid, threads_per_block, shared_bytes, stream>>>(
                static_cast<const T*>(q.gpu_data), static_cast<const T*>(k.gpu_data), static_cast<const T*>(v.gpu_data),
                mask ? static_cast<const Mask*>(mask->gpu_data) : nullptr, static_cast<T*>(output.gpu_data), p,
                quantized[0].view(), quantized[1].view(), quantized[2].view(), packed && q.w % 4 == 0,
                static_cast<float*>(scratch.gpu_data), count);
        };
        const bool narrow_mask = mask && mask->elemsize == 2u;
        if (q.elemsize == 4u)
        {
            if (!narrow_mask) launch(float{}, float{});
            else if (bf16) launch(float{}, MhaBFloat{});
            else launch(float{}, __half{});
        }
        else if (bf16)
        {
            if (narrow_mask) launch(MhaBFloat{}, MhaBFloat{});
            else launch(MhaBFloat{}, float{});
        }
        else
        {
            if (narrow_mask) launch(__half{}, __half{});
            else launch(__half{}, float{});
        }
        return check_launch("attention");
    }

    static int compact_context(const std::vector<CudaMat>& projected, CudaMat& output_blob, bool bf16, cudaStream_t stream)
    {
        const CudaMat& q = projected[0];
        const CudaMat& k = projected[1];
        const CudaMat& v = projected[2];
        const CudaMat* mask = projected.size() == 4 ? &projected[3] : nullptr;
        const int threads_per_block = 256;
        const dim3 blocks_per_grid(1 + (q.h - 1) / 8, q.c);
        const auto launch = [&](auto mask_ptr) {
            multiheadattention_context_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float*>(q.gpu_data), static_cast<const float*>(k.gpu_data), static_cast<const float*>(v.gpu_data),
                mask_ptr, static_cast<float*>(output_blob.gpu_data), q.h, k.h, q.cstep, k.cstep, v.cstep, output_blob.cstep,
                mask ? mask->w : 0, mask && mask->c > 1 ? mask->cstep : 0);
        };
        if (!mask || mask->elemsize == 4u)
            launch(mask ? static_cast<const float*>(mask->gpu_data) : nullptr);
        else if (bf16)
            launch(static_cast<const MhaBFloat*>(mask->gpu_data));
        else
            launch(static_cast<const __half*>(mask->gpu_data));
        return check_launch("compact attention");
    }

    // Tiled projections read four values and write two. Their row widths and
    // freshly allocated head strides preserve the alignment of each base.
    static bool projection_aligned(const CudaMat& src, const CudaMat& dst)
    {
        // A matrix view can keep its owner's allocator and refcount after
        // its data pointer moves. Only the head tensors are newly allocated.
        const bool check_input = src.dims == 2 || (src.allocator && src.allocator->type == CudaAllocator::Custom);
        const bool check_output = dst.dims == 2 || (dst.allocator && dst.allocator->type == CudaAllocator::Custom);
        return (!check_input || reinterpret_cast<size_t>(src.gpu_data) % (4 * src.elemsize) == 0)
               && (!check_output || reinterpret_cast<size_t>(dst.gpu_data) % (2 * dst.elemsize) == 0);
    }

    template<class Input, class Output>
    static int launch_projection(const CudaMat& src, CudaMat& dst, const CudaMat& weight, const CudaMat& bias, float scale, cudaStream_t stream)
    {
        const int depth = src.w * src.c;
        const int cols = dst.w * dst.c;
        if (src.dims == 3 && src.h >= 16 && src.h <= 65535 * 32 && src.w % 16 == 0 && cols % 32 == 0 && depth >= 64
            && projection_aligned(src, dst))
        {
            const MhaProjection p = projection(src, dst, weight, bias, scale);
            // Short projections expose too few independent 32 x 32 tiles.
            const bool small = (size_t)(cols / 32) * ((src.h + 31) / 32) < 64;
            const int tile = small ? 16 : 32;
            const int threads_per_block = tile * 4;
            const dim3 blocks_per_grid(cols / tile, 1 + (src.h - 1) / tile);
            auto kernel = small ? multiheadattention_tile_kernel<Input, Output, true, 16>
                                : multiheadattention_tile_kernel<Input, Output, true, 32>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(p, MhaProjection{}, MhaProjection{}, 0, 0);
            return check_launch("projection");
        }

        const dim3 threads_per_block(16, 16);
        const dim3 blocks_per_grid((cols + 15) / 16, (src.h + 15) / 16);
        const Input* input = static_cast<const Input*>(src.gpu_data);
        Output* output = static_cast<Output*>(dst.gpu_data) + (size_t)(dst.h - src.h) * dst.w;
        const float* w = static_cast<const float*>(weight.gpu_data);
        const float* b = static_cast<const float*>(bias.gpu_data);
        if (src.dims == 3)
            multiheadattention_kernel<Input, Output, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, w, b, src.h, cols, depth, src.w, src.cstep, scale);
        else
            multiheadattention_kernel<Input, Output, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, w, b, src.h, cols, depth, dst.w, dst.cstep, scale);
        return check_launch("projection");
    }

    static int project(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weight,
                       const CudaMat& bias, float scale, bool bf16, cudaStream_t stream)
    {
        if (input_blob.elemsize == 4u && output_blob.elemsize == 4u)
            return launch_projection<float, float>(input_blob, output_blob, weight, bias, scale, stream);
        else if (input_blob.elemsize == 4u)
        {
            if (bf16)
                return launch_projection<float, MhaBFloat>(input_blob, output_blob, weight, bias, scale, stream);
            else
                return launch_projection<float, __half>(input_blob, output_blob, weight, bias, scale, stream);
        }
        else if (output_blob.elemsize == 4u)
        {
            if (bf16)
                return launch_projection<MhaBFloat, float>(input_blob, output_blob, weight, bias, scale, stream);
            else
                return launch_projection<__half, float>(input_blob, output_blob, weight, bias, scale, stream);
        }
        else if (bf16)
            return launch_projection<MhaBFloat, MhaBFloat>(input_blob, output_blob, weight, bias, scale, stream);
        else
            return launch_projection<__half, __half>(input_blob, output_blob, weight, bias, scale, stream);
    }

    static int project_qkv(const CudaMat* const inputs[3], CudaMat* projected, const CudaMat* weights,
                           const CudaMat* biases, float scale, bool bf16, cudaStream_t stream)
    {
        // Without a cache all three destinations use FP32. A single grid
        // shares the available SMs across short and long projection matrices.
        const int q_tiles = 1 + (inputs[0]->h - 1) / 32;
        const int kv_tiles = 1 + (inputs[1]->h - 1) / 32;
        // A 16-column tile also fits heads that are not a multiple of 32.
        const bool narrow = projected[0].w % 32 != 0;
        const int grid_limit = narrow ? 65535 / 2 : 65535;
        bool tiled = projected[0].w % 16 == 0 && q_tiles + 2 * kv_tiles <= grid_limit && (q_tiles > 1 || kv_tiles > 1);
        for (int i = 0; i < 3; i++)
        {
            if (tiled && (!inputs[i]->refcount || inputs[i]->w < 64 || inputs[i]->w % 16 != 0 || !projection_aligned(*inputs[i], projected[i])))
                tiled = false;
        }
        if (!tiled)
        {
            for (int i = 0; i < 3; ++i)
            {
                const int status = project(*inputs[i], projected[i], weights[i], biases[i], i ? 1.f : scale, bf16, stream);
                if (status != 0)
                    return status;
            }
            return 0;
        }

        const MhaProjection q = projection(*inputs[0], projected[0], weights[0], biases[0], scale);
        const MhaProjection k = projection(*inputs[1], projected[1], weights[1], biases[1], 1.f);
        const MhaProjection v = projection(*inputs[2], projected[2], weights[2], biases[2], 1.f);
        const int cols = projected[0].w * projected[0].c;
        const bool small = narrow || (size_t)(cols / 32) * (q_tiles + 2 * kv_tiles) < 64;
        const int tile = small ? 16 : 32;
        const int q_blocks = 1 + (q.rows - 1) / tile;
        const int kv_blocks = 1 + (k.rows - 1) / tile;
        const int threads_per_block = tile * 4;
        // The wider tile halves the grid size, so use it only when enough
        // independent blocks remain to cover multiple waves of work.
        const bool wide = q.head_width % 64 == 0 && q.depth >= 256 && k.depth >= 256 && v.depth >= 256
                          && (size_t)(cols / 64) * (q_tiles + 2 * kv_tiles) >= 128;
        const dim3 blocks_per_grid(cols / (wide ? 64 : tile), q_blocks + 2 * kv_blocks);
        const auto launch = [&](auto input) {
            using Input = decltype(input);
            auto kernel = small ? multiheadattention_tile_kernel<Input, float, false, 16>
                         : wide ? multiheadattention_tile_kernel<Input, float, false, 32, 2>
                                : multiheadattention_tile_kernel<Input, float, false, 32>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(q, k, v, q_blocks, kv_blocks);
        };
        if (inputs[0]->elemsize == 4u)
            launch(float{});
        else if (bf16)
            launch(MhaBFloat{});
        else
            launch(__half{});
        return check_launch("projection");
    }

    // Decode has one input row. A warp computes one matrix-vector result,
    // and the remaining blocks copy the old KV rows into the new cache.
    template<class T>
    static __device__ __forceinline__ void decode_dot(MhaProjection p, int col, size_t dst)
    {
        const int lane = threadIdx.x % 32;
        const T* x = static_cast<const T*>(p.input);
        const float* w = p.weight + (size_t)col * p.depth;
        float sum = 0.f;
        for (int i = lane; i < p.depth; i += 32)
            sum = fmaf((float)x[i], w[i], sum);
        #pragma unroll
        for (int i = 16; i; i >>= 1)
            sum += __shfl_down_sync(0xffffffff, sum, i);
        if (!lane)
            static_cast<T*>(p.output)[dst] = (sum + p.bias[col]) * p.scale;
    }

    template<class T>
    static __global__ void multiheadattention_decode_kernel(MhaProjection q, MhaProjection k, MhaProjection v,
                                                             const T* old_k, const T* old_v,
                                                             size_t kstep, size_t vstep, size_t prefix,
                                                             int proj_blocks, int copy_blocks)
    {
        const int block = blockIdx.x;
        if (block < 3 * proj_blocks)
        {
            const int group = block / proj_blocks;
            const int col = (block - group * proj_blocks) * 4 + threadIdx.x / 32;
            const MhaProjection p = group == 0 ? q : group == 1 ? k : v;
            const size_t pos = (size_t)(col / p.head_width) * p.head_stride + col % p.head_width;
            decode_dot<T>(p, col, pos + (group == 0 ? 0 : prefix));
            return;
        }

        const int id = block - 3 * proj_blocks;
        const size_t head = id / copy_blocks;
        const size_t i = (size_t)(id % copy_blocks) * blockDim.x + threadIdx.x;
        if (i < prefix)
        {
            static_cast<T*>(k.output)[head * k.head_stride + i] = old_k[head * kstep + i];
            static_cast<T*>(v.output)[head * v.head_stride + i] = old_v[head * vstep + i];
        }
    }

    template<class T>
    static __global__ void multiheadattention_decode_output_kernel(MhaProjection p, int cols)
    {
        const int col = blockIdx.x * 4 + threadIdx.x / 32;
        if (col < cols)
            decode_dot<T>(p, col, col);
    }

    template<class T>
    static int decode(const CudaMat* const inputs[3], const CudaMat* past,
                      std::vector<CudaMat>& projected, CudaMat& context, CudaMat& output_blob,
                      const MultiHeadAttentionCudaWeights& model, float scale, bool bf16, CudaAllocator* workspace, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        const size_t prefix = (size_t)past[0].w * past[0].h;
        const int proj_blocks = context.w * context.c / 4;
        const int copy_blocks = (int)((prefix + threads_per_block - 1) / threads_per_block);
        const int blocks_per_grid = 3 * proj_blocks + copy_blocks * context.c;
        multiheadattention_decode_kernel<T><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            projection(*inputs[0], projected[0], model.weights[0], model.biases[0], scale),
            projection(*inputs[1], projected[1], model.weights[1], model.biases[1], 1.f),
            projection(*inputs[2], projected[2], model.weights[2], model.biases[2], 1.f),
            static_cast<const T*>(past[0].gpu_data), static_cast<const T*>(past[1].gpu_data),
            past[0].cstep, past[1].cstep, prefix, proj_blocks, copy_blocks);
        int ret = check_launch("decode projection and cache copy");
        if (ret)
            return ret;
        ret = attention(projected, context, false, false, bf16, workspace, stream);
        if (ret)
            return ret;
        multiheadattention_decode_output_kernel<T><<<1 + (output_blob.w - 1) / 4, threads_per_block, 0, stream>>>(
            projection(context, output_blob, model.weights[3], model.biases[3], 1.f), output_blob.w);
        return check_launch("decode output projection");
    }

    int multiheadattention_cuda(const CudaMat* const inputs[3], const CudaMat* past, bool reuse,
                                std::vector<CudaMat>& projected, CudaMat& context, CudaMat& output_blob,
                                const MultiHeadAttentionCudaWeights& model, float scale, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  get_stream returned %d", ret);
            return ret;
        }
        CudaAllocator* workspace = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        const bool packed = opt.use_int8_storage && opt.use_int8_arithmetic;
        const bool bf16 = opt.use_bf16_storage;
        // Self-attention appends one token. Only a contiguous one-row
        // context can be read directly by the final matrix-vector product.
        if (past && !reuse && !model.bits && inputs[0]->h == 1 && inputs[1]->h == 1 && inputs[2]->h == 1
            && context.w % 8 == 0 && context.cstep == (size_t)context.w
            && (size_t)context.w * context.c <= 8192 && past[0].h <= 4096 && inputs[0]->w >= 32)
        {
            if (context.elemsize == 4u)
                return decode<float>(inputs, past, projected, context, output_blob, model, scale, false, workspace, stream);
            if (bf16)
                return decode<MhaBFloat>(inputs, past, projected, context, output_blob, model, scale, true, workspace, stream);
            return decode<__half>(inputs, past, projected, context, output_blob, model, scale, false, workspace, stream);
        }
        if (past && !reuse)
        {
            for (int i = 0; i < 2; ++i)
            {
                const CudaMat& src = past[i];
                CudaMat& dst = projected[i + 1];
                const size_t bytes = src.elemsize;
                const cudaError_t err = cudaMemcpy2DAsync(dst.gpu_data, dst.cstep * bytes, src.gpu_data, src.cstep * bytes,
                                                          (size_t)src.w * src.h * bytes, src.c, cudaMemcpyDeviceToDevice, stream);
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  cache %d copy failed  %s", i, cudaGetErrorString(err));
                    return -1;
                }
            }
        }

        const auto project_one = [&](const CudaMat& src, CudaMat& dst, int i) {
            const float alpha = i == 0 ? scale : 1.f;
            if (model.bits)
                return project_quantized(src, dst, model, i, alpha, packed, workspace, stream);
            return project(src, dst, model.weights[i], model.biases[i], alpha, bf16, stream);
        };

        const CudaMat& q = projected[0];
        const CudaMat& k = projected[1];
        if (!model.bits && !past && q.elemsize == 4u)
        {
            ret = project_qkv(inputs, projected.data(), model.weights, model.biases, scale, bf16, stream);
            if (ret)
                return ret;
        }
        else
        {
            for (int i = 0; i < (reuse ? 1 : 3); ++i)
            {
                ret = project_one(*inputs[i], projected[i], i);
                if (ret)
                    return ret;
            }
        }

        const bool int8_attention = model.bits == 8 && !model.block_size;
        const bool compact = !int8_attention && !past && q.elemsize == 4u && q.w == 32 && q.c <= 65535
                             && q.h >= 8 && k.h > 64 && k.h <= 128
                             && (!k.allocator || k.allocator->type != CudaAllocator::Custom
                                 || (reinterpret_cast<size_t>(k.gpu_data) | reinterpret_cast<size_t>(projected[2].gpu_data)) % 16 == 0);
        // Two batched products amortize their launch overhead on sufficiently
        // large score matrices. Cap the padded score workspace at 32 MiB.
        const size_t rows = (size_t)q.c * q.h;
        const bool dense = !model.bits && !past && q.elemsize == 4u && q.w >= 64
                           && q.h >= 48 && k.h >= 48 && k.h <= 4096
                           && rows * k.h >= 64u * 1024u && rows * ((k.h + 7) / 8 * 8) <= 8u * 1024u * 1024u;
        // Each warp needs only its two rows of unnormalized scores. Use
        // bounded tile counts to keep register and shared memory use low.
        const bool prefill64 = !model.bits && !past && q.elemsize == 4u && projected.size() == 3
                               && q.w == 64 && q.c <= 65535 && q.h >= 48 && rows >= 128
                               && k.h >= 48 && k.h <= 288
                               && workspace->type != CudaAllocator::Custom
                               && (!k.allocator || k.allocator->type != CudaAllocator::Custom);
        if (compact)
            ret = compact_context(projected, context, bf16, stream);
        else if (prefill64)
        {
            const CudaMat& v = projected[2];
            const int threads_per_block = 128;
            const dim3 blocks_per_grid(1 + (q.h - 1) / 8, q.c);
            auto kernel = k.h <= 96 ? multiheadattention_prefill64_kernel<3>
                        : k.h <= 160 ? multiheadattention_prefill64_kernel<5>
                        : k.h <= 224 ? multiheadattention_prefill64_kernel<7>
                                     : multiheadattention_prefill64_kernel<9>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const float*>(q.gpu_data), static_cast<const float*>(k.gpu_data),
                static_cast<const float*>(v.gpu_data), static_cast<float*>(context.gpu_data),
                q.h, k.h, q.cstep, k.cstep, v.cstep, context.cstep);
            ret = check_launch("prefill64");
        }
        else if (dense)
            ret = dense_context(projected, context, workspace, stream, cmd, opt);
        else
            ret = attention(projected, context, int8_attention, packed, bf16, workspace, stream);
        if (ret)
            return ret;
        return project_one(context, output_blob, 3);
    }

} // namespace ncnn

#endif // NCNN_CUDA
