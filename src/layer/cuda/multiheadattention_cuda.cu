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

    template<class Input, class Output>
    static void launch_projection(const CudaMat& src, CudaMat& dst, const CudaMat& weight, const CudaMat& bias, float scale)
    {
        const int depth = src.w * src.c;
        const int cols = dst.w * dst.c;
        const dim3 threads_per_block(16, 16);
        const dim3 blocks_per_grid((cols + 15) / 16, (src.h + 15) / 16);
        const Input* input = static_cast<const Input*>(src.gpu_data);
        Output* output = static_cast<Output*>(dst.gpu_data) + (size_t)(dst.h - src.h) * dst.w;
        const float* w = static_cast<const float*>(weight.gpu_data);
        const float* b = static_cast<const float*>(bias.gpu_data);
        if (src.dims == 3)
            multiheadattention_kernel<Input, Output, true><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                input, output, w, b, src.h, cols, depth, src.w, src.cstep, scale);
        else
            multiheadattention_kernel<Input, Output, false><<<blocks_per_grid, threads_per_block, 0, cudaStreamLegacy>>>(
                input, output, w, b, src.h, cols, depth, dst.w, dst.cstep, scale);
    }

    int multiheadattention_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& weight,
                                const CudaMat& bias, float scale, bool bf16, const CudaMat* past)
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
                                                      past->c, cudaMemcpyDeviceToDevice, cudaStreamLegacy);
            if (copy != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  cache copy failed  %s", cudaGetErrorString(copy));
                return -1;
            }
        }
        if (input_blob.elemsize == 4u && output_blob.elemsize == 4u)
            launch_projection<float, float>(input_blob, output_blob, weight, bias, scale);
        else if (input_blob.elemsize == 4u)
        {
            if (bf16)
                launch_projection<float, MhaBFloat>(input_blob, output_blob, weight, bias, scale);
            else
                launch_projection<float, __half>(input_blob, output_blob, weight, bias, scale);
        }
        else if (output_blob.elemsize == 4u)
        {
            if (bf16)
                launch_projection<MhaBFloat, float>(input_blob, output_blob, weight, bias, scale);
            else
                launch_projection<__half, float>(input_blob, output_blob, weight, bias, scale);
        }
        else if (bf16)
            launch_projection<MhaBFloat, MhaBFloat>(input_blob, output_blob, weight, bias, scale);
        else
            launch_projection<__half, __half>(input_blob, output_blob, weight, bias, scale);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA MultiHeadAttention forward failed  projection kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
