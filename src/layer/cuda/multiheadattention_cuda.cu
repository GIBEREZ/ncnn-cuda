// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "multiheadattention_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

    // Contiguous 32-column tiles never straddle a head. Q, K and V may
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

    template<class Input, class Output, bool merge>
    static __global__ void multiheadattention_tile_kernel(MhaProjection q, MhaProjection k, MhaProjection v,
                                                          int q_tiles, int kv_tiles)
    {
        // Four adjacent lanes read one 16-element segment. The two padding
        // columns separate their transposed stores into disjoint shared banks.
        // Alternate two buffers so that the next writes can overlap
        // the current reads. One block barrier per K tile suffices.
        __shared__ __align__(8) float a[2][16][34];
        __shared__ __align__(8) float b[2][16][34];
        int tile = blockIdx.y;
        MhaProjection p = q;
        if (!merge && tile >= q_tiles)
        {
            tile -= q_tiles;
            p = tile < kv_tiles ? k : v;
            if (tile >= kv_tiles)
                tile -= kv_tiles;
        }

        const int row = tile * 32;
        const int col = blockIdx.x * 32;
        const int x = (threadIdx.x % 16) * 2;
        const int y = (threadIdx.x / 16) * 2;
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
        float2 sums[4] = {bias, bias, bias, bias};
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

            // A thread owns two consecutive columns and two pairs of
            // rows. All shared row strides and pair offsets are even.
            #pragma unroll
            for (int t = 0; t < 16; t++)
            {
                const float2 coeff = *reinterpret_cast<const float2*>(&b[stage][t][x]);
                #pragma unroll
                for (int i = 0; i < 2; i++)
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

        const int out_pitch = merge ? gridDim.x * 32 : p.head_width;
        const size_t off = merge ? col : (size_t)(col / p.head_width) * p.head_stride + col % p.head_width;
        Output* dst = static_cast<Output*>(p.output) + off + x;
        #pragma unroll
        for (int i = 0; i < 4; i++)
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

    template<class Input, class Output>
    static int launch_projection(const CudaMat& src, CudaMat& dst, const CudaMat& weight, const CudaMat& bias, float scale, cudaStream_t stream)
    {
        const int depth = src.w * src.c;
        const int cols = dst.w * dst.c;
        if (src.dims == 3 && src.h >= 16 && src.h <= 65535 * 32 && src.w % 32 == 0 && cols % 32 == 0 && depth >= 64)
        {
            const MhaProjection p = projection(src, dst, weight, bias, scale);
            const int threads_per_block = 128;
            const dim3 blocks_per_grid(cols / 32, (src.h + 31) / 32);
            multiheadattention_tile_kernel<Input, Output, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                p, MhaProjection{}, MhaProjection{}, 0, 0);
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
            if (!inputs[i]->refcount || inputs[i]->w < 64 || inputs[i]->w % 16 != 0)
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
        const int threads_per_block = 128;
        const dim3 blocks_per_grid(projected[0].w * projected[0].c / 32, q_tiles + 2 * kv_tiles);
        if (inputs[0]->elemsize == 4u)
            multiheadattention_tile_kernel<float, float, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(q, k, v, q_tiles, kv_tiles);
        else if (opt.use_bf16_storage)
            multiheadattention_tile_kernel<MhaBFloat, float, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(q, k, v, q_tiles, kv_tiles);
        else
            multiheadattention_tile_kernel<__half, float, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(q, k, v, q_tiles, kv_tiles);
        return check_projection_launch();
    }

} // namespace ncnn

#endif // NCNN_CUDA
