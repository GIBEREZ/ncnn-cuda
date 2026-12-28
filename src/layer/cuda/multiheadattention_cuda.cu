// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "multiheadattention_cuda.h"

#if NCNN_CUDA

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

    template<class Input, class Output, bool merge, int Tile>
    static __global__ void multiheadattention_tile_kernel(MhaProjection q, MhaProjection k, MhaProjection v,
                                                          int q_tiles, int kv_tiles)
    {
        // Four adjacent lanes read one 16-element segment. The two padding
        // columns separate their transposed stores into disjoint shared banks.
        // Alternate two buffers so that the next writes can overlap
        // the current reads. One block barrier per K tile suffices.
        __shared__ __align__(8) float a[2][16][Tile + 2];
        __shared__ __align__(8) float b[2][16][Tile + 2];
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
        const int col = blockIdx.x * Tile;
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
        float4 weights = *reinterpret_cast<const float4*>(w);
        const float2 bias = *reinterpret_cast<const float2*>(p.bias + col + x);
        float2 sums[Tile / 8];
        #pragma unroll
        for (int i = 0; i < Tile / 8; i++)
            sums[i] = bias;
        int next_head = p.head_width;
        int stage = 0;
        for (int base = 0; base < p.depth; base += 16)
        {
            #pragma unroll
            for (int i = 0; i < 4; i++)
                a[stage][first + i][line] = (float)data.values[i];
            b[stage][first][line] = weights.x;
            b[stage][first + 1][line] = weights.y;
            b[stage][first + 2][line] = weights.z;
            b[stage][first + 3][line] = weights.w;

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
                weights = *reinterpret_cast<const float4*>(w + base + 16);
            }
            __syncthreads();

            // A thread owns two consecutive columns and one or two pairs of
            // rows. All shared row strides and pair offsets are even.
            #pragma unroll
            for (int t = 0; t < 16; t++)
            {
                const float2 coeff = *reinterpret_cast<const float2*>(&b[stage][t][x]);
                #pragma unroll
                for (int i = 0; i < Tile / 16; i++)
                {
                    const float2 value = *reinterpret_cast<const float2*>(&a[stage][t][y + 16 * i]);
                    sums[2 * i].x = fmaf(value.x, coeff.x, sums[2 * i].x);
                    sums[2 * i].y = fmaf(value.x, coeff.y, sums[2 * i].y);
                    sums[2 * i + 1].x = fmaf(value.y, coeff.x, sums[2 * i + 1].x);
                    sums[2 * i + 1].y = fmaf(value.y, coeff.y, sums[2 * i + 1].y);
                }
            }
            stage ^= 1;
        }

        const int out_pitch = merge ? gridDim.x * Tile : p.head_width;
        const size_t off = merge ? col : (size_t)(col / p.head_width) * p.head_stride + col % p.head_width;
        Output* dst = static_cast<Output*>(p.output) + off + x;
        #pragma unroll
        for (int i = 0; i < Tile / 8; i++)
        {
            const int r = row + y + (i & 1) + 16 * (i / 2);
            if (r < p.rows)
            {
                MhaPack<Output, 2> pair;
                pair.values[0] = sums[i].x * p.scale;
                pair.values[1] = sums[i].y * p.scale;
                *reinterpret_cast<MhaPack<Output, 2>*>(dst + (size_t)r * out_pitch) = pair;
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

    int multiheadattention_cuda_context(const std::vector<CudaMat>& projected, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        const CudaMat& q = projected[0];
        const CudaMat& k = projected[1];
        const CudaMat& v = projected[2];
        const CudaMat* mask = projected.size() == 4 ? &projected[3] : nullptr;
        if (mask && (!mask->gpu_data || mask->empty() || mask->dims < 2 || mask->dims > 3 || mask->w < k.h || mask->h < q.h
                     || (mask->c != 1 && mask->c != q.c)
                     || (mask->elemsize != 4u && !(mask->elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))))
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  invalid attention mask shape or storage");
            return -1;
        }
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  get_stream returned %d", ret);
            return ret;
        }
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
        else if (opt.use_bf16_storage)
            launch(static_cast<const MhaBFloat*>(mask->gpu_data));
        else
            launch(static_cast<const __half*>(mask->gpu_data));
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  context kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    static int check_projection_launch()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  projection kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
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
        if (src.dims == 3 && src.h >= 16 && src.h <= 65535 * 32 && src.w % 32 == 0 && cols % 32 == 0 && depth >= 64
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
            return check_projection_launch();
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
        return check_projection_launch();
    }

    static int project(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weight,
                       const CudaMat& bias, float scale, bool bf16, const CudaMat* past, cudaStream_t stream)
    {
        if (!weight.gpu_data || !bias.gpu_data)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  missing projection weights or bias");
            return -100;
        }
        if (past)
        {
            const size_t bytes = past->elemsize;
            const cudaError_t copy = cudaMemcpy2DAsync(output_blob.gpu_data, output_blob.cstep * bytes,
                                                      past->gpu_data, past->cstep * bytes, (size_t)past->w * past->h * bytes,
                                                      past->c, cudaMemcpyDeviceToDevice, stream);
            if (copy != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  cache copy failed  %s", cudaGetErrorString(copy));
                return -1;
            }
        }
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

    int multiheadattention_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weight,
                                const CudaMat& bias, float scale, const CudaMat* past, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  get_stream returned %d", ret);
            return ret;
        }

        return project(input_blob, output_blob, weight, bias, scale, opt.use_bf16_storage, past, stream);
    }

    int multiheadattention_cuda_qkv(const CudaMat* const inputs[3], CudaMat* projected, const CudaMat* weights,
                                    const CudaMat* biases, float scale, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  get_stream returned %d", ret);
            return ret;
        }

        // Without a cache all three destinations use FP32. A single grid
        // shares the available SMs across short and long projection matrices.
        const int q_tiles = 1 + (inputs[0]->h - 1) / 32;
        const int kv_tiles = 1 + (inputs[1]->h - 1) / 32;
        bool tiled = projected[0].w % 32 == 0 && q_tiles + 2 * kv_tiles <= 65535 && (q_tiles > 1 || kv_tiles > 1);
        for (int i = 0; i < 3; i++)
        {
            if (!weights[i].gpu_data || !biases[i].gpu_data)
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  missing projection %d weights or bias", i);
                return -100;
            }
            if (tiled && (!inputs[i]->refcount || inputs[i]->w < 64 || inputs[i]->w % 16 != 0 || !projection_aligned(*inputs[i], projected[i])))
                tiled = false;
        }
        if (!tiled)
        {
            for (int i = 0; i < 3; ++i)
            {
                const int status = project(*inputs[i], projected[i], weights[i], biases[i], i ? 1.f : scale, opt.use_bf16_storage, nullptr, stream);
                if (status != 0)
                    return status;
            }
            return 0;
        }

        const MhaProjection q = projection(*inputs[0], projected[0], weights[0], biases[0], scale);
        const MhaProjection k = projection(*inputs[1], projected[1], weights[1], biases[1], 1.f);
        const MhaProjection v = projection(*inputs[2], projected[2], weights[2], biases[2], 1.f);
        const int cols = projected[0].w * projected[0].c;
        const bool small = (size_t)(cols / 32) * (q_tiles + 2 * kv_tiles) < 64;
        const int tile = small ? 16 : 32;
        const int q_blocks = 1 + (q.rows - 1) / tile;
        const int kv_blocks = 1 + (k.rows - 1) / tile;
        const int threads_per_block = tile * 4;
        const dim3 blocks_per_grid(cols / tile, q_blocks + 2 * kv_blocks);
        const auto launch = [&](auto input) {
            using Input = decltype(input);
            auto kernel = small ? multiheadattention_tile_kernel<Input, float, false, 16>
                                : multiheadattention_tile_kernel<Input, float, false, 32>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(q, k, v, q_blocks, kv_blocks);
        };
        if (inputs[0]->elemsize == 4u)
            launch(float{});
        else if (opt.use_bf16_storage)
            launch(MhaBFloat{});
        else
            launch(__half{});
        return check_projection_launch();
    }

} // namespace ncnn

#endif // NCNN_CUDA
