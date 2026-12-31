// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution_cuda.h"

#if NCNN_CUDA

#include "command.h"
#include "gpu.h"

#include <algorithm>
#ifdef _WIN32
#include <cwchar>
#endif
#include <limits.h>

#include <cublas_v2.h>
#include <cudnn.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#if NCNN_INT8
#include <mma.h>
#endif

namespace ncnn {

static int convolution_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static __device__ __forceinline__ float convolution_cuda_activation(float v, int activation_type, float param0, float param1)
{
    if (activation_type == 1)
    {
        v = fmaxf(v, 0.f);
    }
    else if (activation_type == 2)
    {
        v = v > 0.f ? v : v * param0;
    }
    else if (activation_type == 3)
    {
        v = fminf(fmaxf(v, param0), param1);
    }
    else if (activation_type == 4)
    {
        v = fminf(fmaxf(v, -88.3762626647949f), 88.3762626647949f);
        v = 1.f / (1.f + expf(-v));
    }
    else if (activation_type == 5)
    {
        v = v * tanhf(logf(expf(v) + 1.f));
    }
    else if (activation_type == 6)
    {
        const float lower = -param1 / param0;
        const float upper = (1.f / param0) + lower;
        if (v < lower)
            v = 0.f;
        else if (v <= upper)
            v = v * (v * param0 + param1);
    }

    return v;
}

static __device__ __forceinline__ unsigned short pack16(float value, bool bf16)
{
    // NCNN rounds BF16 halfway cases up in unsigned bit representation.
    return bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16)
                : __half_as_ushort(__float2half_rn(value));
}

static __device__ __forceinline__ float unpack16(unsigned short bits, bool bf16)
{
    return bf16 ? __uint_as_float((unsigned)bits << 16) : __half2float(__ushort_as_half(bits));
}

template<bool BF16, typename T>
static __device__ __forceinline__ float4 convolution_load4(const T* p)
{
    if constexpr (sizeof(T) == sizeof(float))
        return *reinterpret_cast<const float4*>(p);
    else
    {
        const ushort4 v = *reinterpret_cast<const ushort4*>(p);
        return make_float4(unpack16(v.x, BF16), unpack16(v.y, BF16), unpack16(v.z, BF16), unpack16(v.w, BF16));
    }
}

// A 64-position by 32-filter tile keeps the complete projection in registers.
// Each half warp owns four filters, with a float4 of adjacent pixels per lane.
// Alternate shared tiles so the next load needs no separate reuse barrier.
template<bool BF16, typename T>
static __global__ void convolution_pointwise_tiled_kernel(
    const T* __restrict__ input, const T* __restrict__ weights, const float* bias, T* output,
    int spatial, int inch, int outch, int in_cstep, int out_cstep, int activation, float param0, float param1)
{
    __shared__ float4 pixels[2][16][16];
    __shared__ __align__(16) float filters[2][32][16];

    const int x = threadIdx.x;
    const int y = threadIdx.y;
    const int tid = y * 16 + x;
    const int pos = blockIdx.x * 64 + x * 4;
    const int oc0 = blockIdx.y * 32;
    const int filter = oc0 + tid / 4;
    float4 sums[4] = {};

    for (int k = 0; k < inch; k += 16)
    {
        const int slot = (k / 16) & 1;
        float4 w = {};
        if (filter < outch)
            w = convolution_load4<BF16>(weights + filter * inch + k + tid % 4 * 4);
        reinterpret_cast<float4*>(filters[slot][tid / 4])[tid % 4] = w;
#pragma unroll
        for (int s = 0; s < 2; s++)
        {
            const int i = y + s * 8;
            float4 v = {};
            if (pos < spatial)
            {
                const T* p = input + (size_t)(k + i) * in_cstep + pos;
                // The narrow path requires complete four-position vectors.
                if (sizeof(T) == 2 || pos + 3 < spatial)
                    v = convolution_load4<BF16>(p);
                else
                {
                    v.x = p[0];
                    if (pos + 1 < spatial) v.y = p[1];
                    if (pos + 2 < spatial) v.z = p[2];
                }
            }
            pixels[slot][i][x] = v;
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 16; i++)
        {
            const float4 v = pixels[slot][i][x];
#pragma unroll
            for (int f = 0; f < 4; f++)
            {
                const float a = filters[slot][y + f * 8][i];
                sums[f].x = fmaf(a, v.x, sums[f].x);
                sums[f].y = fmaf(a, v.y, sums[f].y);
                sums[f].z = fmaf(a, v.z, sums[f].z);
                sums[f].w = fmaf(a, v.w, sums[f].w);
            }
        }
    }

    if (pos >= spatial)
        return;
#pragma unroll
    for (int f = 0; f < 4; f++)
    {
        const int oc = oc0 + y + f * 8;
        if (oc >= outch)
            continue;
        const float b = bias ? bias[oc] : 0.f;
        float4 v = make_float4(sums[f].x + b, sums[f].y + b, sums[f].z + b, sums[f].w + b);
        if (activation)
        {
            v.x = convolution_cuda_activation(v.x, activation, param0, param1);
            v.y = convolution_cuda_activation(v.y, activation, param0, param1);
            v.z = convolution_cuda_activation(v.z, activation, param0, param1);
            v.w = convolution_cuda_activation(v.w, activation, param0, param1);
        }
        T* out = output + (size_t)oc * out_cstep + pos;
        if constexpr (sizeof(T) == 2)
            *reinterpret_cast<ushort4*>(out) = make_ushort4(pack16(v.x, BF16), pack16(v.y, BF16), pack16(v.z, BF16), pack16(v.w, BF16));
        else if (pos + 3 < spatial)
            *reinterpret_cast<float4*>(out) = v;
        else
        {
            out[0] = v.x;
            if (pos + 1 < spatial) out[1] = v.y;
            if (pos + 2 < spatial) out[2] = v.z;
        }
    }
}

// Each block computes 16 channels at 32 output positions. Reuse the input
// and weight tiles across channels and positions, then finish bias and
// activation before writing the output (including strided projections).
static __global__ void convolution_pointwise_kernel(
    const float* input, const float* weights, const float* bias, float* output,
    int inw, int outw, int spatial, int inch, int outch, int in_cstep, int out_cstep,
    int stride_w, int stride_h, int activation, float param0, float param1)
{
    __shared__ float input_tile[16][32];
    __shared__ float weight_tile[16][16];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * 32 + lane;
    const int pos = blockIdx.x * 32 + lane;
    const int oc = blockIdx.y * 16 + warp;
    int src = pos;
    if (stride_w != 1 || stride_h != 1)
    {
        const int y = pos / outw;
        src = y * stride_h * inw + (pos - y * outw) * stride_w;
    }

    float sum0 = 0.f;
    float sum1 = 0.f;
    for (int k = 0; k < inch; k += 16)
    {
        const int weight_channel = blockIdx.y * 16 + tid / 16;
        const int weight_k = k + tid % 16;
        weight_tile[tid / 16][tid % 16] = weight_channel < outch && weight_k < inch ? weights[weight_channel * inch + weight_k] : 0.f;
        input_tile[warp][lane] = pos < spatial && k + warp < inch ? input[(size_t)(k + warp) * in_cstep + src] : 0.f;
        input_tile[warp + 8][lane] = pos < spatial && k + warp + 8 < inch ? input[(size_t)(k + warp + 8) * in_cstep + src] : 0.f;
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 16; i++)
        {
            const float val = input_tile[i][lane];
            sum0 = fmaf(val, weight_tile[warp][i], sum0);
            sum1 = fmaf(val, weight_tile[warp + 8][i], sum1);
        }
        __syncthreads();
    }

    if (pos < spatial && oc < outch)
    {
        output[(size_t)oc * out_cstep + pos] = convolution_cuda_activation(sum0 + (bias ? bias[oc] : 0.f), activation, param0, param1);
        if (oc + 8 < outch)
            output[(size_t)(oc + 8) * out_cstep + pos] = convolution_cuda_activation(sum1 + (bias ? bias[oc + 8] : 0.f), activation, param0, param1);
    }
}



static __global__ void convolution_rgb3x3s2_kernel(
    const float* input, const float* weights, const float* bias, float* output,
    int inw, int inh, int outw, int outh, int in_cstep, int out_cstep,
    int pad_left, int pad_top, float pad_value, int activation, float param0, float param1)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= outw || y >= outh)
        return;

    const int oc = blockIdx.z * 4;
    float sum[4] = {};
#pragma unroll
    for (int q = 0; q < 3; q++)
    {
#pragma unroll
        for (int ky = 0; ky < 3; ky++)
        {
            const int iy = y * 2 - pad_top + ky;
#pragma unroll
            for (int kx = 0; kx < 3; kx++)
            {
                const int ix = x * 2 - pad_left + kx;
                const float v = (unsigned)ix < (unsigned)inw && (unsigned)iy < (unsigned)inh
                                ? input[(size_t)q * in_cstep + iy * inw + ix] : pad_value;
#pragma unroll
                for (int c = 0; c < 4; c++)
                    sum[c] = fmaf(v, weights[(oc + c) * 27 + q * 9 + ky * 3 + kx], sum[c]);
            }
        }
    }
#pragma unroll
    for (int c = 0; c < 4; c++)
        output[(size_t)(oc + c) * out_cstep + y * outw + x] = convolution_cuda_activation(sum[c] + (bias ? bias[oc + c] : 0.f), activation, param0, param1);
}

// Successive lanes write neighboring output positions in all nine im2col rows.
static __global__ void convolution_im2col3x3_kernel(
    const float* input, float* col, int inw, int inh, int in_cstep, int outw,
    int spatial, int stride, int pad_left, int pad_top, float pad_value, const float* bias, float* output, int outch, int out_cstep)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= spatial)
        return;
    const int q = blockIdx.y;
    // GEMM accumulates into the broadcast bias when no activation follows.
    if (bias)
    {
        for (int oc = q; oc < outch; oc += gridDim.y)
            output[(size_t)oc * out_cstep + n] = bias[oc];
    }
    const int y = n / outw;
    const int x = n - y * outw;
    const float* channel = input + (size_t)q * in_cstep;
    float* dst = col + (size_t)q * 9 * spatial + n;
#pragma unroll
    for (int ky = 0; ky < 3; ky++)
    {
        const int iy = stride * y - pad_top + ky;
#pragma unroll
        for (int kx = 0; kx < 3; kx++)
        {
            const int ix = stride * x - pad_left + kx;
            dst[(size_t)(ky * 3 + kx) * spatial] = (unsigned)ix < (unsigned)inw && (unsigned)iy < (unsigned)inh ? channel[iy * inw + ix] : pad_value;
        }
    }
}

__global__ void convolution_im2col_vec4_kernel(
    const float* input,
    float* col,
    int inch,
    int inh,
    int inw,
    int in_cstep,
    int outh,
    int outw,
    int kernel_h,
    int kernel_w,
    int stride_h,
    int stride_w,
    int dilation_h,
    int dilation_w,
    int pad_top,
    int pad_left,
    int K,
    int N,
    float pad_value)
{
    const int n0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (n0 >= N)
        return;

    const int k = blockIdx.y * blockDim.y + threadIdx.y;
    if (k >= K)
        return;

    const int maxk = kernel_h * kernel_w;
    const int ic = k / maxk;
    const int kk = k - ic * maxk;
    const int ky = kk / kernel_w;
    const int kx = kk - ky * kernel_w;
    const int ih_base = ky * dilation_h - pad_top;
    const int iw_base = kx * dilation_w - pad_left;

    float values[8];
    const int oh0 = n0 / outw;
    const int ow0 = n0 - oh0 * outw;
    const int ih = oh0 * stride_h + ih_base;
    const int iw0 = ow0 * stride_w + iw_base;
    if (ow0 + 7 < outw)
    {
#pragma unroll
        for (int t = 0; t < 8; t++)
        {
            const int iw = iw0 + t * stride_w;
            values[t] = pad_value;
            if ((unsigned)ic < (unsigned)inch && (unsigned)ih < (unsigned)inh && (unsigned)iw < (unsigned)inw)
                values[t] = input[(size_t)ic * in_cstep + (size_t)ih * inw + iw];
        }
    }
    else
    {
#pragma unroll
        for (int t = 0; t < 8; t++)
        {
            const int n = n0 + t;
            values[t] = pad_value;
            if (n >= N)
                continue;

            const int oh = n / outw;
            const int ow = n - oh * outw;
            const int iy = oh * stride_h + ih_base;
            const int ix = ow * stride_w + iw_base;
            if ((unsigned)ic < (unsigned)inch && (unsigned)iy < (unsigned)inh && (unsigned)ix < (unsigned)inw)
                values[t] = input[(size_t)ic * in_cstep + (size_t)iy * inw + ix];
        }
    }

    float* outptr = col + (size_t)k * N + n0;
    if ((N & 7) == 0 && n0 + 7 < N && reinterpret_cast<size_t>(col) % alignof(float4) == 0)
    {
        reinterpret_cast<float4*>(outptr)[0] = make_float4(values[0], values[1], values[2], values[3]);
        reinterpret_cast<float4*>(outptr)[1] = make_float4(values[4], values[5], values[6], values[7]);
    }
    else
    {
#pragma unroll
        for (int t = 0; t < 8; t++)
        {
            if (n0 + t < N)
                outptr[t] = values[t];
        }
    }
}

// Separable F(4,3) transforms. Transpose between the two one-dimensional
// passes so both axes use exactly the same coefficients.
struct Winograd43Weight
{
    static __device__ void apply(const float* x, float* y)
    {
        y[0] = x[0] * 0.25f;
        y[1] = -(x[0] + x[1] + x[2]) / 6.f;
        y[2] = (-x[0] + x[1] - x[2]) / 6.f;
        y[3] = (x[0] + 2.f * x[1] + 4.f * x[2]) / 24.f;
        y[4] = (x[0] - 2.f * x[1] + 4.f * x[2]) / 24.f;
        y[5] = x[2];
    }
};

struct Winograd43Input
{
    static __device__ void apply(const float* x, float* y)
    {
        y[0] = 4.f * x[0] - 5.f * x[2] + x[4];
        y[1] = x[3] + x[4] - 4.f * (x[1] + x[2]);
        y[2] = x[4] - x[3] + 4.f * (x[1] - x[2]);
        y[3] = x[4] - x[2] + 2.f * (x[3] - x[1]);
        y[4] = x[4] - x[2] + 2.f * (x[1] - x[3]);
        y[5] = 4.f * x[1] - 5.f * x[3] + x[5];
    }
};

struct Winograd43Output
{
    static __device__ void apply(const float* x, float* y)
    {
        const float a = x[1] + x[2], b = x[3] + x[4];
        const float c = x[1] - x[2], d = x[3] - x[4];
        y[0] = x[0] + a + b;
        y[1] = c + 2.f * d;
        y[2] = a + 4.f * b;
        y[3] = c + 8.f * d + x[5];
    }
};

template<int In, int Out, class Transform>
static __device__ __forceinline__ void convolution_cuda_transform_square(const float (&src)[In][In], float (&dst)[Out][Out])
{
    float transpose[Out][In];
#pragma unroll
    for (int y = 0; y < In; y++)
    {
        float row[Out];
        Transform::apply(src[y], row);
#pragma unroll
        for (int x = 0; x < Out; x++) transpose[x][y] = row[x];
    }
#pragma unroll
    for (int x = 0; x < Out; x++)
    {
        float column[Out];
        Transform::apply(transpose[x], column);
#pragma unroll
        for (int y = 0; y < Out; y++) dst[y][x] = column[y];
    }
}

static __global__ void convolution_winograd43_weight_kernel(const float* weights, float* transformed, int channels)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= channels) return;
    float kernel[3][3], tile[6][6];
#pragma unroll
    for (int y = 0; y < 3; y++)
#pragma unroll
        for (int x = 0; x < 3; x++) kernel[y][x] = weights[idx * 9 + y * 3 + x];
    convolution_cuda_transform_square<3, 6, Winograd43Weight>(kernel, tile);
#pragma unroll
    for (int y = 0; y < 6; y++)
#pragma unroll
        for (int x = 0; x < 6; x++) transformed[(size_t)(y * 6 + x) * channels + idx] = tile[y][x];
}

static __global__ void convolution_winograd43_input_kernel(const float* input, float* transformed, int inw, int inh,
    int cstep, int inch, int blocks, int block_w, int pad_left, int pad_top, float pad_value)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= inch * blocks) return;
    const int q = idx / blocks, tile_id = idx % blocks;
    const int y0 = tile_id / block_w * 4 - pad_top;
    const int x0 = tile_id % block_w * 4 - pad_left;
    float patch[6][6], tile[6][6];
#pragma unroll
    for (int y = 0; y < 6; y++)
#pragma unroll
        for (int x = 0; x < 6; x++)
            patch[y][x] = (unsigned)(y0 + y) < (unsigned)inh && (unsigned)(x0 + x) < (unsigned)inw
                           ? input[(size_t)q * cstep + (y0 + y) * inw + x0 + x] : pad_value;
    convolution_cuda_transform_square<6, 6, Winograd43Input>(patch, tile);
#pragma unroll
    for (int y = 0; y < 6; y++)
#pragma unroll
        for (int x = 0; x < 6; x++) transformed[(size_t)(y * 6 + x) * inch * blocks + idx] = tile[y][x];
}

static __global__ void convolution_winograd43_output_kernel(const float* transformed, const float* bias, float* output,
    int outw, int outh, int cstep, int outch, int blocks, int block_w, int activation, float param0, float param1)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outch * blocks) return;
    const int oc = idx / blocks, tile_id = idx % blocks;
    const int y0 = tile_id / block_w * 4;
    const int x0 = tile_id % block_w * 4;
    float tile[6][6], patch[4][4];
#pragma unroll
    for (int y = 0; y < 6; y++)
#pragma unroll
        for (int x = 0; x < 6; x++) tile[y][x] = transformed[(size_t)(y * 6 + x) * outch * blocks + idx];
    convolution_cuda_transform_square<6, 4, Winograd43Output>(tile, patch);
    const float b = bias ? bias[oc] : 0.f;
#pragma unroll
    for (int y = 0; y < 4; y++)
#pragma unroll
        for (int x = 0; x < 4; x++)
            if (y0 + y < outh && x0 + x < outw)
                output[(size_t)oc * cstep + (y0 + y) * outw + x0 + x] = convolution_cuda_activation(patch[y][x] + b, activation, param0, param1);
}


#define CONVOLUTION_CUDA_WINOGRAD_TILE 2
#define CONVOLUTION_CUDA_WINOGRAD_SIZE 16

__global__ void convolution_winograd23_weight_kernel(
    const float* weight,
    float* transformed_weight,
    int inch,
    int outch)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= CONVOLUTION_CUDA_WINOGRAD_SIZE * outch * inch)
        return;

    const int transform = index / (outch * inch);
    const int rem = index - transform * outch * inch;
    const int oc = rem / inch;
    const int q = rem - oc * inch;
    const float* g = weight + ((size_t)oc * inch + q) * 9;

    float temp[4][3];
    temp[0][0] = g[0];
    temp[0][1] = g[1];
    temp[0][2] = g[2];
    temp[1][0] = (g[0] + g[3] + g[6]) * 0.5f;
    temp[1][1] = (g[1] + g[4] + g[7]) * 0.5f;
    temp[1][2] = (g[2] + g[5] + g[8]) * 0.5f;
    temp[2][0] = (g[0] - g[3] + g[6]) * 0.5f;
    temp[2][1] = (g[1] - g[4] + g[7]) * 0.5f;
    temp[2][2] = (g[2] - g[5] + g[8]) * 0.5f;
    temp[3][0] = g[6];
    temp[3][1] = g[7];
    temp[3][2] = g[8];

    float transformed[4][4];
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        transformed[i][0] = temp[i][0];
        transformed[i][1] = (temp[i][0] + temp[i][1] + temp[i][2]) * 0.5f;
        transformed[i][2] = (temp[i][0] - temp[i][1] + temp[i][2]) * 0.5f;
        transformed[i][3] = temp[i][2];
    }

    transformed_weight[index] = transformed[transform >> 2][transform & 3];
}

__global__ void convolution_winograd23_input_kernel(
    const float* input,
    float* transformed_input,
    int inch,
    int inh,
    int inw,
    int in_cstep,
    int outh,
    int outw,
    int pad_top,
    int pad_left,
    int block_count,
    int block_w,
    float pad_value)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= inch * block_count)
        return;

    const int q = index / block_count;
    const int block = index - q * block_count;
    const int by = block / block_w;
    const int bx = block - by * block_w;
    const int y0 = by * CONVOLUTION_CUDA_WINOGRAD_TILE - pad_top;
    const int x0 = bx * CONVOLUTION_CUDA_WINOGRAD_TILE - pad_left;
    const float* inptr = input + (size_t)q * in_cstep;

    float d[4][4];
#pragma unroll
    for (int y = 0; y < 4; y++)
    {
        const int iy = y0 + y;
#pragma unroll
        for (int x = 0; x < 4; x++)
        {
            const int ix = x0 + x;
            d[y][x] = (unsigned)iy < (unsigned)inh && (unsigned)ix < (unsigned)inw ? inptr[(size_t)iy * inw + ix] : pad_value;
        }
    }

    float temp[4][4];
#pragma unroll
    for (int x = 0; x < 4; x++)
    {
        temp[0][x] = d[0][x] - d[2][x];
        temp[1][x] = d[1][x] + d[2][x];
        temp[2][x] = -d[1][x] + d[2][x];
        temp[3][x] = d[1][x] - d[3][x];
    }

    float transformed[4][4];
#pragma unroll
    for (int y = 0; y < 4; y++)
    {
        transformed[y][0] = temp[y][0] - temp[y][2];
        transformed[y][1] = temp[y][1] + temp[y][2];
        transformed[y][2] = -temp[y][1] + temp[y][2];
        transformed[y][3] = temp[y][1] - temp[y][3];
    }

#pragma unroll
    for (int y = 0; y < 4; y++)
    {
#pragma unroll
        for (int x = 0; x < 4; x++)
        {
            const int transform = y * 4 + x;
            transformed_input[(size_t)transform * inch * block_count + (size_t)q * block_count + block] = transformed[y][x];
        }
    }
}

__global__ void convolution_winograd23_output_kernel(
    const float* transformed_output,
    const float* bias,
    float* output,
    int outch,
    int outh,
    int outw,
    int out_cstep,
    int block_count,
    int block_w,
    int bias_term,
    int activation_type,
    float param0,
    float param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= outch * block_count)
        return;

    const int oc = index / block_count;
    const int block = index - oc * block_count;
    const int by = block / block_w;
    if (by * CONVOLUTION_CUDA_WINOGRAD_TILE >= outh)
        return;
    const int bx = block - by * block_w;

    float m[4][4];
#pragma unroll
    for (int y = 0; y < 4; y++)
    {
#pragma unroll
        for (int x = 0; x < 4; x++)
        {
            const int transform = y * 4 + x;
            m[y][x] = transformed_output[(size_t)transform * outch * block_count + (size_t)oc * block_count + block];
        }
    }

    float temp[2][4];
#pragma unroll
    for (int x = 0; x < 4; x++)
    {
        temp[0][x] = m[0][x] + m[1][x] + m[2][x];
        temp[1][x] = m[1][x] - m[2][x] - m[3][x];
    }

    float values[2][2];
#pragma unroll
    for (int y = 0; y < 2; y++)
    {
        values[y][0] = temp[y][0] + temp[y][1] + temp[y][2];
        values[y][1] = temp[y][1] - temp[y][2] - temp[y][3];
    }

    const float b = bias_term ? bias[oc] : 0.f;
    float* outptr = output + (size_t)oc * out_cstep + (size_t)(by * CONVOLUTION_CUDA_WINOGRAD_TILE) * outw + bx * CONVOLUTION_CUDA_WINOGRAD_TILE;
#pragma unroll
    for (int y = 0; y < 2; y++)
    {
        const int oy = by * CONVOLUTION_CUDA_WINOGRAD_TILE + y;
        if (oy >= outh)
            continue;
#pragma unroll
        for (int x = 0; x < 2; x++)
        {
            const int ox = bx * CONVOLUTION_CUDA_WINOGRAD_TILE + x;
            if (ox < outw)
                outptr[(size_t)y * outw + x] = convolution_cuda_activation(values[y][x] + b, activation_type, param0, param1);
        }
    }
}

__global__ void convolution_bias_activation_kernel(
    float* output,
    const float* bias,
    int outch,
    int outh,
    int outw,
    int out_cstep,
    int bias_term,
    int activation_type,
    float param0,
    float param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial_size = outh * outw;
    const int total = outch * spatial_size;
    if (index >= total)
        return;

    const int oc = index / spatial_size;
    const int spatial = index - oc * spatial_size;
    float* p = output + (size_t)oc * out_cstep + spatial;

    float v = *p;
    if (bias_term)
        v += bias[oc];

    *p = convolution_cuda_activation(v, activation_type, param0, param1);
}

static int convolution_cuda_compute_output_size(
    int inw,
    int inh,
    int kernel_w,
    int kernel_h,
    int stride_w,
    int stride_h,
    int dilation_w,
    int dilation_h,
    int pad_left,
    int pad_right,
    int pad_top,
    int pad_bottom,
    int& outw,
    int& outh,
    int& effective_pad_left,
    int& effective_pad_top)
{
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

    effective_pad_left = pad_left;
    effective_pad_top = pad_top;

    if (pad_left == -233 && pad_right == -233 && pad_top == -233 && pad_bottom == -233)
    {
        outw = (inw + stride_w - 1) / stride_w;
        outh = (inh + stride_h - 1) / stride_h;
        int wpad = (outw - 1) * stride_w + kernel_extent_w - inw;
        int hpad = (outh - 1) * stride_h + kernel_extent_h - inh;
        if (wpad < 0) wpad = 0;
        if (hpad < 0) hpad = 0;
        effective_pad_left = wpad / 2;
        effective_pad_top = hpad / 2;
    }
    else if (pad_left == -234 && pad_right == -234 && pad_top == -234 && pad_bottom == -234)
    {
        outw = (inw + stride_w - 1) / stride_w;
        outh = (inh + stride_h - 1) / stride_h;
        int wpad = (outw - 1) * stride_w + kernel_extent_w - inw;
        int hpad = (outh - 1) * stride_h + kernel_extent_h - inh;
        if (wpad < 0) wpad = 0;
        if (hpad < 0) hpad = 0;
        effective_pad_left = wpad - wpad / 2;
        effective_pad_top = hpad - hpad / 2;
    }
    else
    {
        outw = (inw + pad_left + pad_right - kernel_extent_w) / stride_w + 1;
        outh = (inh + pad_top + pad_bottom - kernel_extent_h) / stride_h + 1;
    }

    return outw > 0 && outh > 0 ? 0 : -100;
}

#if NCNN_INT8
struct ConvolutionInt8Geometry
{
    int w, h, channels, in_cstep;
    int outw, outh, outputs, out_cstep;
    int kw, kh, sw, sh, dw, dh, left, top;
    int weight_stride;
    signed char padding;
};

struct ConvolutionInt8Output
{
    void* data;
    const float* descales;
    const float* bias;
    int activation;
    float param0, param1;
    bool requantize;
    float scale;
};

static __device__ __forceinline__ signed char convolution_quantize(float x)
{
    return (signed char)roundf(fminf(127.f, fmaxf(-127.f, x)));
}

static __device__ __forceinline__ void convolution_store_int8(const ConvolutionInt8Output& out, int q, size_t offset, int accum)
{
    // Match the separate FP32 dequantization and bias addition before NCNN's activation.
    float v = __fmul_rn((float)accum, out.descales[q]);
    if (out.bias) v += out.bias[q];
    v = convolution_cuda_activation(v, out.activation, out.param0, out.param1);
    if (out.requantize)
        ((signed char*)out.data)[offset] = convolution_quantize(v * out.scale);
    else
        ((float*)out.data)[offset] = v;
}

template<typename T>
static __device__ __forceinline__ signed char convolution_sample_int8(const T* input, int offset, float scale);

template<>
__device__ __forceinline__ signed char convolution_sample_int8<float>(const float* input, int offset, float scale)
{
    return convolution_quantize(input[offset] * scale);
}

template<>
__device__ __forceinline__ signed char convolution_sample_int8<signed char>(const signed char* input, int offset, float)
{
    return input[offset];
}

// Short pointwise projections need no patch or accumulator matrix. Each lane
// packs a single pixel across four channels, then reuses it for four filters.
template<typename T>
static __global__ void convolution_pointwise_int8_kernel(const T* input, const int* weights, ConvolutionInt8Geometry g,
                                                        float scale, ConvolutionInt8Output out)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= g.outw * g.outh)
        return;
    const int oc = blockIdx.y * 4;
    int sums[4] = {};
    for (int q = 0; q < g.channels; q += 4)
    {
        unsigned int packed = 0;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const signed char v = convolution_sample_int8(input + (size_t)(q + i) * g.in_cstep, pos, scale);
            packed |= (unsigned int)(unsigned char)v << (i * 8);
        }
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
            const int w = weights[(size_t)(oc + j) * (g.weight_stride / 4) + q / 4];
#if __CUDA_ARCH__ >= 610
            sums[j] = __dp4a((int)packed, w, sums[j]);
#else
#pragma unroll
            for (int i = 0; i < 4; i++)
                sums[j] += (int)(signed char)(packed >> (i * 8)) * (int)(signed char)((unsigned int)w >> (i * 8));
#endif
        }
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
        convolution_store_int8(out, oc + j, (size_t)(oc + j) * g.out_cstep + pos, sums[j]);
}

// A column-major patch matrix, with neighbouring threads accessing neighbouring image positions.
template<typename T>
static __global__ void convolution_im2col_int8_kernel(const T* input, signed char* columns, ConvolutionInt8Geometry g,
                                              float scale, int leading_dim)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= leading_dim) return;
    for (int k = blockIdx.y; k < g.weight_stride; k += gridDim.y)
    {
        signed char v = 0;
        if (pos < g.outw * g.outh && k < g.channels * g.kh * g.kw)
        {
            const int x = pos % g.outw * g.sw - g.left + k % g.kw * g.dw;
            const int y = pos / g.outw * g.sh - g.top + k / g.kw % g.kh * g.dh;
            v = g.padding;
            if ((unsigned)x < (unsigned)g.w && (unsigned)y < (unsigned)g.h)
                v = convolution_sample_int8(input, k / (g.kw * g.kh) * g.in_cstep + y * g.w + x, scale);
        }
        columns[(size_t)k * leading_dim + pos] = v;
    }
}

// RGB inputs have only 27 coefficients. Pack each image patch once for 32 output
// channels, then compute the dot products and activation in a single launch.
static __global__ void convolution_rgb3x3_int8_kernel(const float* input, const int* weights, ConvolutionInt8Geometry g,
                                              float scale, ConvolutionInt8Output out)
{
    __shared__ int patches[7][32];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int pos = blockIdx.x * 32 + lane;
    const int x0 = pos % g.outw * g.sw - g.left;
    const int y0 = pos / g.outw * g.sh - g.top;
    for (int word = warp; word < 7; word += 4)
    {
        unsigned int packed = 0;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int k = word * 4 + i;
            const int x = x0 + k % 3;
            const int y = y0 + k / 3 % 3;
            signed char v = g.padding;
            if (k < 27 && pos < g.outw * g.outh && (unsigned)x < (unsigned)g.w && (unsigned)y < (unsigned)g.h)
                v = convolution_quantize(input[(k / 9) * g.in_cstep + y * g.w + x] * scale);
            packed |= (unsigned int)(unsigned char)v << (i * 8);
        }
        patches[word][lane] = (int)packed;
    }
    __syncthreads();
    if (pos >= g.outw * g.outh) return;
#pragma unroll
    for (int r = 0; r < 8; r++)
    {
        const int oc = blockIdx.y * 32 + r * 4 + warp;
        int sum = 0;
#pragma unroll
        for (int i = 0; i < 7; i++)
        {
            const int v = patches[i][lane];
            const int w = weights[oc * 8 + i];
#if __CUDA_ARCH__ >= 610
            sum = __dp4a(v, w, sum);
#else
#pragma unroll
            for (int b = 0; b < 4; b++)
                sum += (int)(signed char)((unsigned int)v >> (b * 8)) * (int)(signed char)((unsigned int)w >> (b * 8));
#endif
        }
        convolution_store_int8(out, oc, (size_t)oc * g.out_cstep + pos, sum);
    }
}

// Quantize the halo once per tile and reuse it for all nine taps of a stride-one convolution.
static __global__ void convolution_im2col3x3_int8_kernel(const float* input, signed char* columns, ConvolutionInt8Geometry g,
                                                  float scale, int ld)
{
    __shared__ signed char tile[10][34];
    const int x0 = blockIdx.x * 32;
    const int y0 = blockIdx.y * 8;
    const int channel = blockIdx.z;
    const float* plane = input + (size_t)channel * g.in_cstep;
    for (int i = threadIdx.y * 32 + threadIdx.x; i < 10 * 34; i += 256)
    {
        int x = x0 + i % 34 - 1;
        int y = y0 + i / 34 - 1;
        tile[i / 34][i % 34] = (unsigned)x < (unsigned)g.w && (unsigned)y < (unsigned)g.h
                                 ? convolution_quantize(plane[y * g.w + x] * scale) : g.padding;
    }
    __syncthreads();
    int x = x0 + threadIdx.x;
    int y = y0 + threadIdx.y;
    if (x >= g.w || y >= g.h) return;
    signed char* dst = columns + (size_t)channel * 9 * ld + y * g.w + x;
#pragma unroll
    for (int j = 0; j < 3; j++)
#pragma unroll
        for (int i = 0; i < 3; i++)
            dst[(size_t)(j * 3 + i) * ld] = tile[threadIdx.y + j][threadIdx.x + i];
}

// Each warp computes a 32-position x 8-channel tensor-core tile. Finish
// requantization in the same block instead of materializing an INT32 image.
static __global__ void convolution_gemm_requant_int8_kernel(const signed char* columns, const signed char* weights,
                                                     int column_stride, ConvolutionInt8Geometry g, ConvolutionInt8Output out)
{
    const int tile_x = blockIdx.x * 32;
    const int tile_q = blockIdx.y * 32 + threadIdx.y * 8;
#if __CUDA_ARCH__ >= 720
    namespace wmma = nvcuda::wmma;
    wmma::fragment<wmma::accumulator, 32, 8, 16, int> acc;
    wmma::fill_fragment(acc, 0);
    __shared__ __align__(32) signed char weight_tile[4][8][16];
    for (int k = 0; k < g.weight_stride; k += 16)
    {
        wmma::fragment<wmma::matrix_a, 32, 8, 16, signed char, wmma::col_major> a;
        wmma::fragment<wmma::matrix_b, 32, 8, 16, signed char, wmma::col_major> b;
        wmma::load_matrix_sync(a, columns + (size_t)k * column_stride + tile_x, column_stride);
        // A 16-byte K step can start midway through a 32-byte WMMA alignment.
        // Gather this warp's 8x16 submatrix at an aligned shared address.
        const signed char* row = weights + (size_t)(tile_q + threadIdx.x / 4) * g.weight_stride + k;
        ((int*)weight_tile[threadIdx.y])[threadIdx.x] = ((const int*)row)[threadIdx.x % 4];
        __syncwarp();
        wmma::load_matrix_sync(b, &weight_tile[threadIdx.y][0][0], 16);
        wmma::mma_sync(acc, a, b, acc);
        __syncwarp();
    }
    __shared__ __align__(32) int tile[4][8][32];
    wmma::store_matrix_sync(&tile[threadIdx.y][0][0], acc, 32, wmma::mem_col_major);
    __syncwarp();
#endif
    for (int q = 0; q < 8; q++)
    {
        const int pos = tile_x + threadIdx.x;
#if __CUDA_ARCH__ >= 720
        const int sum = tile[threadIdx.y][q][threadIdx.x];
#else
        int sum = 0;
        for (int k = 0; k < g.weight_stride; k++)
            sum += columns[(size_t)k * column_stride + pos] * weights[(size_t)(tile_q + q) * g.weight_stride + k];
#endif
        convolution_store_int8(out, tile_q + q, (size_t)(tile_q + q) * g.out_cstep + pos, sum);
    }
}

static __global__ void convolution_finish_int8_kernel(const int* sums, int leading_dim, ConvolutionInt8Geometry g, ConvolutionInt8Output out)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= g.outw * g.outh) return;
    for (int q = blockIdx.y; q < g.outputs; q += gridDim.y)
        convolution_store_int8(out, q, (size_t)q * g.out_cstep + pos, sums[(size_t)q * leading_dim + pos]);
}

// A warp owns 8x4 positions for several filters. At stride one it also
// computes four more rows. Alternate the shared tiles so each four-channel
// step needs only one barrier, including partial spatial and output tiles.
template<int Stride>
static __global__ void convolution_tile3x3_int8_kernel(const float* input, const signed char* weights, ConvolutionInt8Geometry g,
                                                       float scale, ConvolutionInt8Output out)
{
    constexpr int strips = Stride == 1 ? 2 : 1;
    constexpr int filters = Stride == 1 ? 4 : 2;
    constexpr int height = 4 * strips;
    constexpr int channels = 4 * filters;
    constexpr int pitch = 7 * Stride + 3;
    constexpr int rows = (height - 1) * Stride + 3;
    constexpr int plane = rows * pitch;
    constexpr int taps = 4 * 9;
    __shared__ int pixels[2][4 * plane];
    __shared__ int coeffs[2][channels][taps];

    const int tid = threadIdx.x;
    const int x = tid % 8;
    const int y = tid / 8 % 4;
    const int oc = tid / 32 * filters;
    const int x0 = blockIdx.x * 8;
    const int y0 = blockIdx.y * height;
    const int oc0 = blockIdx.z * channels;
    int sums[filters][strips] = {};

    for (int base = 0; base < g.channels; base += 4)
    {
        const int slot = base / 4 % 2;
#pragma unroll
        for (int i = tid; i < 4 * plane; i += 128)
        {
            const int q = base + i / plane;
            const int ix = x0 * Stride - g.left + i % pitch;
            const int iy = y0 * Stride - g.top + i / pitch % rows;
            int value = g.padding;
            if ((unsigned)ix < (unsigned)g.w && (unsigned)iy < (unsigned)g.h)
                value = convolution_quantize(input[(size_t)q * g.in_cstep + (size_t)iy * g.w + ix] * scale);
            pixels[slot][i] = value;
        }
#pragma unroll
        for (int i = tid; i < channels * taps; i += 128)
        {
            const int p = oc0 + i / taps;
            coeffs[slot][i / taps][i % taps] = p < g.outputs ? (int)weights[(size_t)p * g.weight_stride + base * 9 + i % taps] : 0;
        }
        __syncthreads();

#pragma unroll 1
        for (int q = 0; q < 4; q++)
        {
#pragma unroll
            for (int k = 0; k < 9; k++)
            {
                const int offset = q * plane + (y * Stride + k / 3) * pitch + x * Stride + k % 3;
#pragma unroll
                for (int f = 0; f < filters; f++)
                {
                    const int w = coeffs[slot][oc + f][q * 9 + k];
#pragma unroll
                    for (int r = 0; r < strips; r++)
                        sums[f][r] += pixels[slot][offset + r * 4 * Stride * pitch] * w;
                }
            }
        }
    }

    if (x0 + x >= g.outw)
        return;
#pragma unroll
    for (int f = 0; f < filters; f++)
    {
        const int p = oc0 + oc + f;
        if (p >= g.outputs)
            continue;
#pragma unroll
        for (int r = 0; r < strips; r++)
        {
            const int oy = y0 + y + r * 4;
            if (oy < g.outh)
                convolution_store_int8(out, p, (size_t)p * g.out_cstep + (size_t)oy * g.outw + x0 + x, sums[f][r]);
        }
    }
}

// The INT8 storage path can require widened arithmetic. A tile reuses each
// quantized patch across 32 filters while keeping the dot products in INT32.
// Both rows are padded to a multiple of four bytes by im2col and load_model.
template<bool Split>
static __global__ void convolution_wide_gemm_int8_kernel(const signed char* columns, const signed char* weights,
                                                         int ld, ConvolutionInt8Geometry g, ConvolutionInt8Output out, int* partials)
{
    __shared__ int4 patches[2][16][8];
    __shared__ int4 filters[2][32][5];

    const int tid = threadIdx.x;
    const int row = tid / 8;
    const int lane = tid % 8;
    const int pos = blockIdx.x * 32 + lane * 4;
    const int oc0 = blockIdx.y * 32;
    int sums[2][4] = {};

    // Alternate tiles so one barrier per 16 taps covers both reuse and publication.
    const int tiles = g.weight_stride / 16;
    const int first = Split ? tiles * blockIdx.z / gridDim.z * 16 : 0;
    const int end = Split ? tiles * (blockIdx.z + 1) / gridDim.z * 16 : g.weight_stride;
    for (int base = first; base < end; base += 16)
    {
        const int slot = base / 16 % 2;
        char4 a = {};
        if (pos < ld)
            a = *reinterpret_cast<const char4*>(columns + (size_t)(base + row) * ld + pos);
        patches[slot][row][lane] = make_int4(a.x, a.y, a.z, a.w);

        const int oc = oc0 + tid / 4;
        char4 b = {};
        if (oc < g.outputs)
            b = *reinterpret_cast<const char4*>(weights + (size_t)oc * g.weight_stride + base + (tid % 4) * 4);
        filters[slot][tid / 4][tid % 4] = make_int4(b.x, b.y, b.z, b.w);
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 4; k++)
        {
            const int4 c0 = filters[slot][row][k];
            const int4 c1 = filters[slot][row + 16][k];
            const int coeffs[2][4] = {{c0.x, c0.y, c0.z, c0.w}, {c1.x, c1.y, c1.z, c1.w}};
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const int4 values = patches[slot][k * 4 + i][lane];
#pragma unroll
                for (int f = 0; f < 2; f++)
                {
                    sums[f][0] += values.x * coeffs[f][i];
                    sums[f][1] += values.y * coeffs[f][i];
                    sums[f][2] += values.z * coeffs[f][i];
                    sums[f][3] += values.w * coeffs[f][i];
                }
            }
        }
    }

#pragma unroll
    for (int f = 0; f < 2; f++)
    {
        const int oc = oc0 + row + f * 16;
        if (oc >= g.outputs)
            continue;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            if (pos + i >= g.outw * g.outh)
                continue;
            if constexpr (Split)
                partials[((size_t)blockIdx.z * g.outputs + oc) * ld + pos + i] = sums[f][i];
            else
                convolution_store_int8(out, oc, (size_t)oc * g.out_cstep + pos + i, sums[f][i]);
        }
    }
}

// Sum complete integer partials before applying bias, activation and scaling.
static __global__ void convolution_reduce_int8_kernel(const int* partials, int ld, int splits,
                                                       ConvolutionInt8Geometry g, ConvolutionInt8Output out)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc = blockIdx.y;
    if (pos >= g.outw * g.outh)
        return;
    int sum = 0;
    for (int s = 0; s < splits; s++)
        sum += partials[((size_t)s * g.outputs + oc) * ld + pos];
    convolution_store_int8(out, oc, (size_t)oc * g.out_cstep + pos, sum);
}

// Pack four consecutive signed taps per word. Consecutive lanes gather
// adjacent positions. Zero-fill the last spatial tile for warp-wide MMA.
template<int Kernel, typename T>
static __global__ void convolution_pack_narrow_int8_kernel(const T* input, unsigned* columns, int ld,
                                                            ConvolutionInt8Geometry g, float scale)
{
    const int pos = blockIdx.x * 32 + threadIdx.x;
    const int group = blockIdx.y * 8 + threadIdx.y;
    unsigned packed = 0;
    if (pos < g.outw * g.outh)
    {
        const int x0 = pos % g.outw * g.sw - g.left;
        const int y0 = pos / g.outw * g.sh - g.top;
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int k = group * 4 + i;
            const int x = x0 + k % Kernel;
            const int y = y0 + k / Kernel % Kernel;
            signed char v = g.padding;
            if ((unsigned)x < (unsigned)g.w && (unsigned)y < (unsigned)g.h)
                v = convolution_sample_int8(input + (size_t)(k / (Kernel * Kernel)) * g.in_cstep, y * g.w + x, scale);
            packed |= (unsigned)(unsigned char)v << (8 * i);
        }
    }
    columns[group * ld + pos] = packed;
}

// Four warps cover a 32-filter by 32-position tile. A warp reuses each
// 16x32 filter fragment across two adjacent 8-column MMA operations.
template<bool Split>
static __global__ void convolution_narrow_int8_kernel(const unsigned* __restrict__ columns,
                                                       const unsigned* __restrict__ weights, int ld,
                                                       ConvolutionInt8Geometry g, ConvolutionInt8Output out, int* partials)
{
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const int row = lane / 4;
    const int offset = lane % 4;
    const int oc0 = blockIdx.y * 32 + warp / 2 * 16 + row;
    const int pos0 = blockIdx.x * 32 + warp % 2 * 16;
    const int tiles = g.weight_stride / 32;
    const int first = tiles * blockIdx.z / gridDim.z;
    const int last = tiles * (blockIdx.z + 1) / gridDim.z;
    const int stride = g.weight_stride / 4;
    int sums[2][4] = {};
#if __CUDA_ARCH__ >= 800
#pragma unroll 4
    for (int t = first; t < last; t++)
    {
        const int k = t * 8 + offset;
        const unsigned* a = weights + oc0 * stride + k;
        const unsigned a0 = a[0], a1 = a[8 * stride], a2 = a[4], a3 = a[8 * stride + 4];
#pragma unroll
        for (int n = 0; n < 2; n++)
        {
            const unsigned* b = columns + k * ld + pos0 + row + 8 * n;
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(sums[n][0]), "+r"(sums[n][1]), "+r"(sums[n][2]), "+r"(sums[n][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b[0]), "r"(b[4 * ld]));
        }
    }
#else
    // A newer GPU can JIT a binary distributed with only older virtual ISA.
    for (int k = first * 8; k < last * 8; k++)
        for (int n = 0; n < 2; n++)
            for (int i = 0; i < 4; i++)
            {
                const unsigned a = weights[(oc0 + i / 2 * 8) * stride + k];
                const unsigned b = columns[k * ld + pos0 + offset * 2 + n * 8 + i % 2];
                for (int j = 0; j < 4; j++)
                    sums[n][i] += (signed char)(a >> (j * 8)) * (signed char)(b >> (j * 8));
            }
#endif
#pragma unroll
    for (int n = 0; n < 2; n++)
    {
#pragma unroll
        for (int i = 0; i < 4; i++)
        {
            const int oc = oc0 + i / 2 * 8;
            const int pos = pos0 + offset * 2 + n * 8 + i % 2;
            if (Split)
                partials[(blockIdx.z * g.outputs + oc) * ld + pos] = sums[n][i];
            else if (pos < g.outw * g.outh)
                convolution_store_int8(out, oc, (size_t)oc * g.out_cstep + pos, sums[n][i]);
        }
    }
}

// When native INT8 arithmetic or storage is disabled, widen the model bytes before multiplication.
template<typename T>
static __global__ void convolution_scalar_int8_kernel(const T* input, const signed char* weights, ConvolutionInt8Geometry g,
                                              float scale, ConvolutionInt8Output out)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= g.outw * g.outh) return;
    for (int p = blockIdx.y; p < g.outputs; p += gridDim.y)
    {
        int sum = 0;
        const signed char* w = weights + (size_t)p * g.weight_stride;
        for (int q = 0; q < g.channels; q++)
            for (int j = 0; j < g.kh; j++)
                for (int i = 0; i < g.kw; i++)
                {
                    int x = pos % g.outw * g.sw - g.left + i * g.dw;
                    int y = pos / g.outw * g.sh - g.top + j * g.dh;
                    int v = g.padding;
                    if ((unsigned)x < (unsigned)g.w && (unsigned)y < (unsigned)g.h)
                        v = convolution_sample_int8(input, q * g.in_cstep + y * g.w + x, scale);
                    sum += v * (int)*w++;
                }
        convolution_store_int8(out, p, (size_t)p * g.out_cstep + pos, sum);
    }
}

int Convolution_cuda::convolution_cuda_int8(const CudaMat& input, CudaMat& output, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (!opt.use_int8_inference || input.empty() || (input.elemsize != 1u && input.elemsize != 4u) ||
        weight_blob.empty() || weight_blob.elemsize != 1u || descale_blob.empty() ||
        input.d != 1 || num_output <= 0 || kernel_w <= 0 || kernel_h <= 0 || stride_w <= 0 || stride_h <= 0 ||
        dilation_w <= 0 || dilation_h <= 0 || weight_data_size / num_output / kernel_w / kernel_h != input.c)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  invalid INT8 input, options or model");
        return -1;
    }
    int outw, outh, left, top;
    if (convolution_cuda_compute_output_size(input.w, input.h, kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h,
                                             pad_left, pad_right, pad_top, pad_bottom, outw, outh, left, top) || outw > (INT_MAX - 3) / outh)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  invalid INT8 output geometry");
        return -100;
    }
    const size_t output_size = int8_scale_term > 100 ? 1u : 4u;
    const int dims = input.dims == 4 ? 4 : 3;
    if (output.empty() || output.w != outw || output.h != outh || output.c != num_output || output.dims != dims ||
        output.d != 1 || output.elemsize != output_size || output.allocator != opt.blob_cudaallocator ||
        !output.refcount || NCNN_XADD(output.refcount, 0) != 1)
    {
        if (dims == 4)
            output.create(outw, outh, 1, num_output, output_size, opt.blob_cudaallocator);
        else
            output.create(outw, outh, num_output, output_size, opt.blob_cudaallocator);
    }
    if (output.empty())
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  INT8 output allocation failed");
        return -100;
    }
    const int K = weight_data_size / num_output;
    const int aligned_k = (K + 15) / 16 * 16;
    const int spatial = outw * outh;
    ConvolutionInt8Geometry g = {input.w, input.h, input.c, (int)input.cstep, outw, outh, num_output, (int)output.cstep,
                                 kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, left, top, aligned_k, (signed char)pad_value};
    ConvolutionInt8Output out = {output.gpu_data, (const float*)descale_blob.gpu_data, (const float*)bias_blob.gpu_data, activation_type,
                                 activation_params.w > 0 ? activation_params[0] : 0.f, activation_params.w > 1 ? activation_params[1] : 0.f,
                                 int8_scale_term > 100, output_scale};
    const dim3 grid((spatial - 1) / 128 + 1, std::min(num_output, 65535));
    const signed char* weights = (const signed char*)weight_blob.gpu_data;
    // Avoid large, mostly idle cuBLAS tiles on narrow spatial maps. Small
    // K and irregular filter rows retain the general GEMM implementation.
    if (opt.use_int8_storage && opt.use_int8_arithmetic && spatial >= 16 && spatial <= 256
        && K >= 256 && K <= 32768 && K % 32 == 0 && num_output >= 64 && num_output <= 65535 && num_output % 32 == 0
        && (kernel_w == 1 || kernel_w == 3) && kernel_h == kernel_w && dilation_w == 1 && dilation_h == 1
        && input.cstep <= INT_MAX && cudadev && cudadev->info.hw_compute_capability_major() >= 8)
    {
        const int x = (spatial + 31) / 32;
        const int y = num_output / 32;
        const int ld = x * 32;
        const int target = std::min(512, 3 * cudadev->info.hw_multiprocessor_count());
        // Split only when the output grid is small. Limit both workspace
        // and reduction cost, with at least 256 signed products per split.
        const int splits = std::max(1, std::min(8, std::min(target / (x * y), K / 256)));
        CudaMat cols, sums;
        CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        cols.create(ld * (K / 4), (size_t)4u, allocator);
        if (cols.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  packed INT8 patch allocation failed");
            return -100;
        }
        if (splits > 1)
        {
            sums.create(ld * num_output * splits, (size_t)4u, allocator);
            if (sums.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  narrow INT32 partial allocation failed");
                return -100;
            }
        }

        unsigned* columns = static_cast<unsigned*>(cols.gpu_data);
        const unsigned* filters = reinterpret_cast<const unsigned*>(weights);
        {
            const dim3 threads_per_block(32, 8);
            const dim3 blocks_per_grid(x, K / 32);
            if (kernel_w == 1)
            {
                if (input.elemsize == 1u)
                    convolution_pack_narrow_int8_kernel<1><<<blocks_per_grid, threads_per_block, 0, stream>>>((const signed char*)input.gpu_data, columns, ld, g, input_scale);
                else
                    convolution_pack_narrow_int8_kernel<1><<<blocks_per_grid, threads_per_block, 0, stream>>>((const float*)input.gpu_data, columns, ld, g, input_scale);
            }
            else
            {
                if (input.elemsize == 1u)
                    convolution_pack_narrow_int8_kernel<3><<<blocks_per_grid, threads_per_block, 0, stream>>>((const signed char*)input.gpu_data, columns, ld, g, input_scale);
                else
                    convolution_pack_narrow_int8_kernel<3><<<blocks_per_grid, threads_per_block, 0, stream>>>((const float*)input.gpu_data, columns, ld, g, input_scale);
            }
            if (convolution_check_launch() != 0)
                return -1;
        }
        const int threads_per_block = 128;
        const dim3 blocks_per_grid(x, y, splits);
        if (splits > 1)
        {
            int* partials = static_cast<int*>(sums.gpu_data);
            convolution_narrow_int8_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(columns, filters, ld, g, out, partials);
            if (convolution_check_launch() != 0)
                return -1;
            convolution_reduce_int8_kernel<<<grid, threads_per_block, 0, stream>>>(partials, ld, splits, g, out);
        }
        else
        {
            convolution_narrow_int8_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(columns, filters, ld, g, out, nullptr);
        }
        return convolution_check_launch();
    }

    const bool tiled_3x3 = input.elemsize == 4u && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1
                           && stride_w == stride_h && (stride_w == 1 || stride_w == 2) && input.c % 4 == 0
                           && outh <= 4 * 65535 && num_output <= 8 * 65535;
    // Bound the additional patch workspace. Keep small, sparse and large
    // workspace cases on the original direct kernels.
    const bool wide_gemm = opt.use_int8_storage && !opt.use_int8_arithmetic && input.elemsize == 4u
                           && num_output >= 16 && num_output <= 65535
                           && (!tiled_3x3 || input.c >= 128 || (input.c >= 64 && num_output >= 64))
                           && input.c > 0 && input.cstep <= (size_t)INT_MAX / input.c
                           && spatial >= 32 && K >= 16
                           && (size_t)spatial * num_output >= 16384
                           && (size_t)aligned_k * ((spatial + 3) / 4 * 4) <= 8u * 1024 * 1024;
    if (!wide_gemm && (!opt.use_int8_arithmetic || !opt.use_int8_storage))
    {
        // Keep the INT32 fallback arithmetic. Reuse each quantized window
        // across the output filters without allocating a patch matrix.
        if (tiled_3x3)
        {
            const int threads_per_block = 128;
            const int height = stride_w == 1 ? 8 : 4;
            const int channels = stride_w == 1 ? 16 : 8;
            const dim3 blocks_per_grid((outw - 1) / 8 + 1, (outh - 1) / height + 1, (num_output - 1) / channels + 1);
            if (stride_w == 1)
                convolution_tile3x3_int8_kernel<1><<<blocks_per_grid, threads_per_block, 0, stream>>>((const float*)input.gpu_data, weights, g, input_scale, out);
            else
                convolution_tile3x3_int8_kernel<2><<<blocks_per_grid, threads_per_block, 0, stream>>>((const float*)input.gpu_data, weights, g, input_scale, out);
        }
        else if (input.elemsize == 1u)
            convolution_scalar_int8_kernel<<<grid, 128, 0, stream>>>((const signed char*)input.gpu_data, weights, g, input_scale, out);
        else
            convolution_scalar_int8_kernel<<<grid, 128, 0, stream>>>((const float*)input.gpu_data, weights, g, input_scale, out);
    }
    else if (!wide_gemm && kernel_w == 1 && kernel_h == 1 && stride_w == 1 && stride_h == 1 && left == 0 && top == 0
             && input.w == outw && input.h == outh && K % 4 == 0 && K <= 64 && num_output % 4 == 0
             && num_output / 4 <= 65535 && (size_t)spatial * weight_data_size <= 4 * 1024 * 1024)
    {
        const int threads_per_block = spatial <= 32 ? 32 : 128;
        const dim3 blocks_per_grid((spatial - 1) / threads_per_block + 1, num_output / 4);
        if (input.elemsize == 1u)
            convolution_pointwise_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                (const signed char*)input.gpu_data, (const int*)weights, g, input_scale, out);
        else
            convolution_pointwise_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                (const float*)input.gpu_data, (const int*)weights, g, input_scale, out);
    }
    else if (!wide_gemm && input.elemsize == 4u && input.c == 3 && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1 &&
             num_output % 32 == 0 && num_output / 32 <= 65535)
    {
        convolution_rgb3x3_int8_kernel<<<dim3((spatial - 1) / 32 + 1, num_output / 32), dim3(32, 4), 0, stream>>>(
            (const float*)input.gpu_data, (const int*)weights, g, input_scale, out);
    }
    else
    {
        cublasHandle_t handle = nullptr;
        const int handle_ret = wide_gemm ? 0 : cmd.get_cublas_handle(handle);
        if (handle_ret != 0)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  get cuBLAS handle returned %d", handle_ret);
            return handle_ret;
        }
        CudaMat cols, sums;
        CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
        const int ld = (spatial + 3) / 4 * 4;
        // A shifted or pitched input may not meet cuBLAS's four-byte
        // alignment requirement. In that case gather only the valid pixels.
        const bool direct = input.elemsize == 1u && spatial % 4 == 0 && kernel_w == 1 && kernel_h == 1 && stride_w == 1 && stride_h == 1 &&
                            input.w == outw && input.h == outh && left == 0 && top == 0 && aligned_k == K &&
                            input.cstep % 4 == 0 && reinterpret_cast<size_t>(input.gpu_data) % 4 == 0;
        const signed char* columns = (const signed char*)input.gpu_data;
        int column_stride = (int)input.cstep;
        if (!direct)
        {
            if (ld > INT_MAX / aligned_k)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  INT8 patch matrix is too large");
                return -100;
            }
            const int size = aligned_k * ld;
            cols.create(size, (size_t)1u, allocator);
            if (cols.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  INT8 patch allocation failed");
                return -100;
            }
            const dim3 patch_grid((ld - 1) / 128 + 1, std::min(aligned_k, 65535));
            if (input.elemsize == 4u && kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1 &&
                dilation_w == 1 && dilation_h == 1 && left == 1 && top == 1 && input.w == outw && input.h == outh &&
                aligned_k == K && ld == spatial && input.c <= 65535 && (outh - 1) / 8 < 65535)
            {
                convolution_im2col3x3_int8_kernel<<<dim3((outw - 1) / 32 + 1, (outh - 1) / 8 + 1, input.c), dim3(32, 8), 0, stream>>>(
                    (const float*)input.gpu_data, (signed char*)cols.gpu_data, g, input_scale, ld);
            }
            else if (input.elemsize == 1u)
                convolution_im2col_int8_kernel<<<patch_grid, 128, 0, stream>>>((const signed char*)input.gpu_data, (signed char*)cols.gpu_data, g, input_scale, ld);
            else
                convolution_im2col_int8_kernel<<<patch_grid, 128, 0, stream>>>((const float*)input.gpu_data, (signed char*)cols.gpu_data, g, input_scale, ld);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  INT8 patch launch %s", cudaGetErrorString(err));
                return -1;
            }
            columns = (const signed char*)cols.gpu_data;
            column_stride = ld;
        }
        if (wide_gemm)
        {
            const int threads_per_block = 128;
            const int x = (spatial - 1) / 32 + 1;
            const int y = (num_output - 1) / 32 + 1;
            // Small images have too few spatial tiles to fill the device.
            // Each extra slice covers at least 128 taps and writes one INT32
            // plane. The tile bound limits the scratch to at most 2 MiB.
            const int splits = (size_t)x * y < 256 ? std::min(16, std::min(512 / (x * y), aligned_k / 128)) : 1;
            if (splits > 1)
            {
                sums.create(ld * num_output * splits, (size_t)4u, allocator);
                if (sums.empty())
                {
                    NCNN_LOGE("  *  CUDA Convolution forward failed  INT32 partial allocation failed");
                    return -100;
                }
                int* partials = static_cast<int*>(sums.gpu_data);
                const dim3 blocks_per_grid(x, y, splits);
                convolution_wide_gemm_int8_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(columns, weights, ld, g, out, partials);
                if (convolution_check_launch() != 0)
                    return -1;
                convolution_reduce_int8_kernel<<<grid, threads_per_block, 0, stream>>>(partials, ld, splits, g, out);
            }
            else
            {
                const dim3 blocks_per_grid(x, y);
                convolution_wide_gemm_int8_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(columns, weights, ld, g, out, nullptr);
            }
            return convolution_check_launch();
        }
        if (out.requantize && spatial % 32 == 0 && column_stride % 32 == 0 && reinterpret_cast<size_t>(columns) % 32 == 0 &&
            num_output % 32 == 0 && num_output / 32 <= 65535 &&
            kernel_w == 3 && kernel_h == 3 && K >= 128 && K <= 1024)
        {
            convolution_gemm_requant_int8_kernel<<<dim3(spatial / 32, num_output / 32), dim3(32, 4), 0, stream>>>(
                columns, weights, column_stride, g, out);
            const cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  INT8 tile GEMM %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }
        // Aliasing the destination is safe only when every GEMM store
        // belongs to a logical output and the finish pass reads that same slot.
        int* accum = (int*)output.gpu_data;
        if (out.requantize || ld != spatial || output.cstep != (size_t)ld)
        {
            if (ld > INT_MAX / num_output)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  INT32 accumulator is too large");
                return -100;
            }
            const int size = ld * num_output;
            sums.create(size, (size_t)4u, allocator);
            if (sums.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  INT32 accumulator allocation failed");
                return -100;
            }
            accum = (int*)sums.gpu_data;
        }
        const int one = 1, zero = 0;
        const cublasStatus_t status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                                    ld, num_output, aligned_k, &one, columns, CUDA_R_8I, column_stride,
                                                    weights, CUDA_R_8I, aligned_k, &zero, accum, CUDA_R_32I, ld,
                                                    CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  INT8 cuBLAS GEMM status %d", (int)status);
            return -1;
        }
        convolution_finish_int8_kernel<<<grid, 128, 0, stream>>>(accum, ld, g, out);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  INT8 kernel launch %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}
#endif // NCNN_INT8

static __global__ void convolution_vector_kernel(const float* input, const float* weights, const float* bias, float* output,
    int inch, int outch, int activation, float param0, float param1)
{
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    if (oc >= outch)
        return;
    const float* filter = weights + (size_t)oc * inch;
    float sum = bias ? bias[oc] : 0.f;
    for (int q = 0; q < inch; q++)
        sum = fmaf(input[q], filter[q], sum);
    output[oc] = convolution_cuda_activation(sum, activation, param0, param1);
}

static __global__ void convolution_dynamic_kernel(const float* input, const float* weights, const float* bias, float* output,
    int inw, int inh, int inch, int in_cstep, int outw, int outh, int outch, int out_cstep,
    int kw, int kh, int weight_cstep, int bias_plane, int bias_cstep, int sw, int sh,
    int dw, int dh, int pad_left, int pad_top, float pad_value, int activation, float param0, float param1)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial = outw * outh;
    if (idx >= spatial * outch)
        return;
    const int oc = idx / spatial;
    const int pos = idx - oc * spatial;
    const int x0 = pos % outw * sw - pad_left;
    const int y0 = pos / outw * sh - pad_top;
    float sum = bias ? bias[(oc / bias_plane) * bias_cstep + oc % bias_plane] : 0.f;
    for (int q = 0; q < inch; q++)
    {
        const float* src = input + (size_t)q * in_cstep;
        const float* filter = weights + (size_t)oc * weight_cstep + q * kw * kh;
        for (int ky = 0; ky < kh; ky++)
        {
            const int iy = y0 + ky * dh;
            for (int kx = 0; kx < kw; kx++)
            {
                const int ix = x0 + kx * dw;
                const float v = (unsigned)iy < (unsigned)inh && (unsigned)ix < (unsigned)inw ? src[iy * inw + ix] : pad_value;
                sum = fmaf(v, filter[ky * kw + kx], sum);
            }
        }
    }
    output[(size_t)oc * out_cstep + pos] = convolution_cuda_activation(sum, activation, param0, param1);
}

// For stride two, a 4-row output tile needs only 6 + K input rows.
// Expand the overlapping windows in registers instead of writing im2col.
// RGB has one short reduction. For deeper 3x3 convolutions, four groups
// share the output tile and merge their partial sums within the block.
template<int K, typename T>
static __global__ void convolution_stride2_kernel(const T* __restrict__ input, const T* __restrict__ weights,
                                                 const float* bias, T* output, int inw, int inh, int outw, int outh,
                                                 size_t in_cstep, size_t out_cstep, int inch, int outch,
                                                 int left, int top, float pad, int activation, float param0, float param1, bool bf16)
{
    constexpr int width = K == 7 ? 16 : 8;
    constexpr int channels = K == 7 ? 32 : 16;
    constexpr int groups = K == 7 ? 1 : 4;
    constexpr int inputs = K == 7 ? 3 : 4;
    constexpr int threads = width * 8;
    constexpr int filters = channels / 8;
    constexpr int pitch = width * 2 + K - 2;
    constexpr int rows = 6 + K;
    constexpr int taps = K * K * inputs;

    __shared__ float window[groups][inputs * rows * pitch];
    __shared__ float filter[groups][channels * taps];

    const int tid = threadIdx.x;
    const int group = threadIdx.y;
    const int x0 = blockIdx.x * width;
    const int y0 = blockIdx.y * 4;
    const int oc0 = blockIdx.z * channels;
    const int x = tid % width;
    const int oc = tid / width;
    if constexpr (sizeof(T) == 2)
        pad = unpack16(pack16(pad, bf16), bf16);

    float sum[filters][4] = {};
    for (int base = 0; base < (K == 7 ? 3 : inch); base += groups * inputs)
    {
        const int first = base + group * inputs;
#pragma unroll
        for (int i = tid; i < inputs * rows * pitch; i += threads)
        {
            const int q = first + i / (rows * pitch);
            const int iy = y0 * 2 - top + i / pitch % rows;
            const int ix = x0 * 2 - left + i % pitch;
            float value = K == 7 || q < inch ? pad : 0.f;
            if ((K == 7 || q < inch) && (unsigned)iy < (unsigned)inh && (unsigned)ix < (unsigned)inw)
            {
                const T v = input[(size_t)q * in_cstep + (size_t)iy * inw + ix];
                value = sizeof(T) == 2 ? unpack16((unsigned short)v, bf16) : (float)v;
            }
            window[group][i] = value;
        }
#pragma unroll
        for (int i = tid; i < channels * taps; i += threads)
        {
            const int p = oc0 + i / taps;
            const int k = first * K * K + i % taps;
            float value = 0.f;
            if (p < outch && (K == 7 || k < inch * K * K))
            {
                const T v = weights[(size_t)p * inch * K * K + k];
                value = sizeof(T) == 2 ? unpack16((unsigned short)v, bf16) : (float)v;
            }
            filter[group][i] = value;
        }
        __syncthreads();

#pragma unroll 1
        for (int q = 0; q < inputs; q++)
        {
#pragma unroll
            for (int ky = 0; ky < K; ky++)
            {
#pragma unroll
                for (int kx = 0; kx < K; kx++)
                {
                    const int k = (q * K + ky) * K + kx;
#pragma unroll
                    for (int f = 0; f < filters; f++)
                    {
                        const float w = filter[group][(oc + f * 8) * taps + k];
#pragma unroll
                        for (int r = 0; r < 4; r++)
                            sum[f][r] = fmaf(window[group][(q * rows + 2 * r + ky) * pitch + 2 * x + kx], w, sum[f][r]);
                    }
                }
            }
        }
        if constexpr (groups > 1)
            __syncthreads();
    }

    if constexpr (groups > 1)
    {
        // Reuse the filter tile after the last reduction step.
        static_assert(channels * taps >= threads * filters * 4);
#pragma unroll
        for (int f = 0; f < filters; f++)
#pragma unroll
            for (int r = 0; r < 4; r++)
                filter[group][(f * 4 + r) * threads + tid] = sum[f][r];
        __syncthreads();
        if (group != 0)
            return;
#pragma unroll
        for (int f = 0; f < filters; f++)
#pragma unroll
            for (int r = 0; r < 4; r++)
#pragma unroll
                for (int g = 1; g < groups; g++)
                    sum[f][r] += filter[g][(f * 4 + r) * threads + tid];
    }

    if (x0 + x >= outw)
        return;
#pragma unroll
    for (int f = 0; f < filters; f++)
    {
        const int p = oc0 + oc + f * 8;
        if (p >= outch)
            continue;
        const float b = bias ? bias[p] : 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++)
        {
            if (y0 + r >= outh)
                continue;
            const float v = convolution_cuda_activation(sum[f][r] + b, activation, param0, param1);
            output[(size_t)p * out_cstep + (size_t)(y0 + r) * outw + x0 + x] = sizeof(T) == 2 ? (T)pack16(v, bf16) : (T)v;
        }
    }
}

static bool use_stride2(const CudaMat& input, const CudaMat& output, int kw, int kh, int sw, int sh, int dw, int dh)
{
    return input.dims == 3 && sw == 2 && sh == 2 && dw == 1 && dh == 1 && kw == kh &&
           ((kw == 7 && input.c == 3) || (kw == 3 && input.c >= 16)) &&
           output.c >= 16 && output.c <= 16 * 65535 && output.h <= 4 * 65535;
}

template<int K, typename T>
static int convolution_stride2(cudaStream_t stream, const CudaMat& input, const CudaMat& weights, const CudaMat& bias, CudaMat& output,
                               int left, int top, float pad, int activation, float param0, float param1, bool bf16)
{
    constexpr int width = K == 7 ? 16 : 8;
    constexpr int channels = K == 7 ? 32 : 16;
    const dim3 threads_per_block(width * 8, K == 7 ? 1 : 4);
    const dim3 blocks_per_grid((output.w - 1) / width + 1, (output.h - 1) / 4 + 1, (output.c - 1) / channels + 1);
    convolution_stride2_kernel<K><<<blocks_per_grid, threads_per_block, 0, stream>>>(
        (const T*)input.gpu_data, (const T*)weights.gpu_data, (const float*)bias.gpu_data, (T*)output.gpu_data,
        input.w, input.h, output.w, output.h, input.cstep, output.cstep, input.c, output.c,
        left, top, pad, activation, param0, param1, bf16);
    return convolution_check_launch();
}

struct ConvolutionGeometry16
{
    int w, h, d, outw, outh, n, k, outch;
    int kw, kh, kd, sw, sh, sd, dw, dh, dd, left, top, front;
    int input_step, output_step, weight_step, bias_plane, bias_step;
    int activation;
    float pad, param0, param1;
};

template<typename T>
static __device__ __forceinline__ T convolution_sample(const T* input, int pos, int k,
                                                       const ConvolutionGeometry16& g, T pad)
{
    const int x = pos % g.outw * g.sw - g.left + k % g.kw * g.dw;
    const int y = pos / g.outw % g.outh * g.sh - g.top + k / g.kw % g.kh * g.dh;
    const int z = pos / (g.outw * g.outh) * g.sd - g.front + k / (g.kw * g.kh) % g.kd * g.dd;
    if ((unsigned)x >= (unsigned)g.w || (unsigned)y >= (unsigned)g.h || (unsigned)z >= (unsigned)g.d)
        return pad;
    const int ic = k / (g.kw * g.kh * g.kd);
    return input[(size_t)ic * g.input_step + ((size_t)z * g.h + y) * g.w + x];
}

static __global__ void convolution_im2col16_kernel(const unsigned short* in, unsigned short* cols, ConvolutionGeometry16 g, bool bf16, int start, int count)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count)
        return;
    const unsigned short pad = pack16(g.pad, bf16);
    for (int k = blockIdx.y; k < g.k; k += gridDim.y)
        cols[(size_t)k * count + pos] = convolution_sample(in, start + pos, k, g, pad);
}

// Compute the output coordinates just once per patch for 3x3 kernels.
// Wider and rectangular kernels gather one filter row at a time.
template<int KW, int Rows = 1>
static __global__ void convolution_gather_rows16_kernel(const unsigned short* in, unsigned short* cols,
                                                         ConvolutionGeometry16 g, bool bf16, int start, int count, int ld)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count)
        return;
    const int row = blockIdx.y * Rows;
    const int ic = Rows == 1 ? row / g.kh : blockIdx.y;
    const int ky = Rows == 1 ? row - ic * g.kh : 0;
    const int oy = (start + pos) / g.outw;
    const int y0 = oy * g.sh - g.top + ky * g.dh;
    const int x0 = (start + pos - oy * g.outw) * g.sw - g.left;
    const unsigned short pad = pack16(g.pad, bf16);
    const unsigned short* channel = in + (size_t)ic * g.input_step;
#pragma unroll
    for (int r = 0; r < Rows; r++)
    {
        const int y = y0 + r * g.dh;
#pragma unroll
        for (int kx = 0; kx < KW; kx++)
        {
            const int x = x0 + kx * g.dw;
            const bool valid = (unsigned)y < (unsigned)g.h && (unsigned)x < (unsigned)g.w;
            cols[(size_t)((row + r) * KW + kx) * ld + pos] = valid ? channel[(size_t)y * g.w + x] : pad;
        }
    }
}

static __global__ void convolution_finish16_kernel(const float* sums, const float* bias, unsigned short* out, ConvolutionGeometry16 g, bool bf16, int start, int count, int ld)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count)
        return;
    for (int oc = blockIdx.y; oc < g.outch; oc += gridDim.y)
    {
        const float v = sums[(size_t)oc * ld + pos] + (bias ? bias[oc] : 0.f);
        out[(size_t)oc * g.output_step + start + pos] = pack16(convolution_cuda_activation(v, g.activation, g.param0, g.param1), bf16);
    }
}

template<bool BF16, bool HalfProduct, bool FloatIO = false>
static __global__ void convolution_direct16_kernel(const void* in, const void* weights, const void* bias, void* out,
                                ConvolutionGeometry16 g, bool weight_fp32, bool bias_fp32)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= g.n)
        return;
    const unsigned short pad = pack16(g.pad, BF16);
    for (int oc = blockIdx.y; oc < g.outch; oc += gridDim.y)
    {
        float sum = 0.f;
        if (bias)
        {
            const size_t i = (size_t)(oc / g.bias_plane) * g.bias_step + oc % g.bias_plane;
            sum = bias_fp32 ? ((const float*)bias)[i] : unpack16(((const unsigned short*)bias)[i], BF16);
        }
        for (int k = 0; k < g.k; k++)
        {
            const float a = FloatIO ? convolution_sample((const float*)in, pos, k, g, g.pad)
                                    : unpack16(convolution_sample((const unsigned short*)in, pos, k, g, pad), BF16);
            const size_t i = (size_t)oc * g.weight_step + k;
            const float b = weight_fp32 ? ((const float*)weights)[i] : unpack16(((const unsigned short*)weights)[i], BF16);
            if (HalfProduct)
                sum += __half2float(__hmul(__float2half_rn(a), __float2half_rn(b)));
            else
                sum = fmaf(a, b, sum);
        }
        const float value = convolution_cuda_activation(sum, g.activation, g.param0, g.param1);
        const size_t index = (size_t)oc * g.output_step + pos;
        if (FloatIO)
            ((float*)out)[index] = value;
        else
            ((unsigned short*)out)[index] = pack16(value, BF16);
    }
}

static int execute16(cudaStream_t stream, const CudaMat& input, const CudaMat& weights, const CudaMat& bias, CudaMat& output,
                     const ConvolutionGeometry16& g, cublasHandle_t handle, CudaAllocator* allocator, const Option& opt)
{
    const bool bf16 = opt.use_bf16_storage;
    const bool half_arithmetic = !bf16 && opt.use_fp16_arithmetic;
    const unsigned short* in = (const unsigned short*)input.gpu_data;
    unsigned short* out = (unsigned short*)output.gpu_data;
    const dim3 grid((g.n - 1) / 128 + 1, g.outch < 65535 ? g.outch : 65535);
    if (handle && !half_arithmetic && input.elemsize == 2u && weights.elemsize == 2u &&
        use_stride2(input, output, g.kw, g.kh, g.sw, g.sh, g.dw, g.dh))
    {
        if (g.kw == 7)
            return convolution_stride2<7, unsigned short>(stream, input, weights, bias, output, g.left, g.top, g.pad, g.activation, g.param0, g.param1, bf16);
        return convolution_stride2<3, unsigned short>(stream, input, weights, bias, output, g.left, g.top, g.pad, g.activation, g.param0, g.param1, bf16);
    }

    // Small convolutions and dynamic filters can fuse bias and activation in one launch.
    if (handle && input.elemsize == 2u && weights.elemsize == 2u && (size_t)g.n * g.k * g.outch >= 128 * 1024)
    {
        const bool pointwise = g.kw * g.kh * g.kd == 1 && g.sw == 1 && g.sh == 1 && g.sd == 1 &&
                               !g.left && !g.top && !g.front && g.outw == g.w && g.outh == g.h && g.n == g.w * g.h * g.d;
        // Fuse the FP32 bias and activation before narrowing the output.
        // A custom allocator can return scalar-aligned storage even for a refcounted tensor.
        if (pointwise && input.dims == 3 && input.refcount && !half_arithmetic && g.n % 4 == 0
            && g.k % 16 == 0 && g.k <= 128 && g.outch >= 32 && g.outch <= 512 && (int64_t)g.outch * g.n >= 64 * 1024
            && (g.input_step | g.output_step) % 4 == 0
            && (reinterpret_cast<size_t>(in) | reinterpret_cast<size_t>(out)) % alignof(ushort4) == 0)
        {
            const dim3 threads_per_block(16, 8);
            const dim3 blocks_per_grid((g.n - 1) / 64 + 1, (g.outch - 1) / 32 + 1);
            if (bf16)
                convolution_pointwise_tiled_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(in,
                    (const unsigned short*)weights.gpu_data, (const float*)bias.gpu_data, out, g.n, g.k, g.outch,
                    g.input_step, g.output_step, g.activation, g.param0, g.param1);
            else
                convolution_pointwise_tiled_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(in,
                    (const unsigned short*)weights.gpu_data, (const float*)bias.gpu_data, out, g.n, g.k, g.outch,
                    g.input_step, g.output_step, g.activation, g.param0, g.param1);
            return convolution_check_launch();
        }

        // Bound im2col and accumulation scratch for long audio clips and video volumes.
        const size_t bytes_per_position = (pointwise ? 0u : (size_t)g.k * 2) + (size_t)g.outch * 4;
        // Keep the tiled GEMM workspace local to this command.
        const size_t budget = (opt.workspace_cudaallocator ? 8u : 2u) * 1024 * 1024;
        const size_t capacity = budget / bytes_per_position;
        int tile = g.n;
        if (capacity < (size_t)tile)
            tile = capacity >= 128 ? (int)(capacity / 128 * 128) : capacity ? (int)capacity : 1;
        const bool gather3x3 = g.d == 1 && g.kw == 3 && g.kh == 3 && g.k / 9 <= 65535;
        // Align every patch row for low-precision GEMM on short, odd-sized
        // maps. Only count valid positions participate in GEMM and conversion.
        const int pitch = gather3x3 && tile >= 32 ? (tile + 7) / 8 * 8 : tile;
        const size_t column_bytes = pointwise ? 0u : alignSize((size_t)g.k * pitch * 2u, 256);
        const size_t bytes = column_bytes + (size_t)pitch * g.outch * sizeof(float);
        if (bytes / sizeof(float) > INT_MAX)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  workspace size overflow");
            return -100;
        }
        CudaMat scratch;
        scratch.create((int)(bytes / sizeof(float)), sizeof(float), allocator);
        if (scratch.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  workspace allocation failed");
            return -100;
        }
        unsigned short* columns = (unsigned short*)scratch.gpu_data;
        float* sums = (float*)((unsigned char*)scratch.gpu_data + column_bytes);
        const bool gather_rows = g.d == 1 && (g.kw == 3 || g.kw == 7) && g.k / g.kw <= 65535;
        const float alpha = 1.f, beta = 0.f;
        const cudaDataType_t dtype = bf16 ? CUDA_R_16BF : CUDA_R_16F;
        const cublasComputeType_t compute = half_arithmetic || bf16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        for (int start = 0; start < g.n;)
        {
            const int count = tile < g.n - start ? tile : g.n - start;
            const int ld = gather3x3 ? pitch : count;
            const dim3 blocks((count - 1) / 128 + 1, grid.y);
            if (!pointwise)
            {
                const dim3 gather(blocks.x, gather_rows ? g.k / g.kw : g.k < 65535 ? g.k : 65535);
                if (gather3x3)
                {
                    const int threads_per_block = count <= 64 ? 64 : 128;
                    const dim3 blocks_per_grid((count - 1) / threads_per_block + 1, g.k / 9);
                    convolution_gather_rows16_kernel<3, 3><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, columns, g, bf16, start, count, ld);
                }
                else if (gather_rows && g.kw == 3)
                    convolution_gather_rows16_kernel<3><<<gather, 128, 0, stream>>>(in, columns, g, bf16, start, count, ld);
                else if (gather_rows)
                    convolution_gather_rows16_kernel<7><<<gather, 128, 0, stream>>>(in, columns, g, bf16, start, count, ld);
                else
                    convolution_im2col16_kernel<<<gather, 128, 0, stream>>>(in, columns, g, bf16, start, count);
                if (convolution_check_launch() != 0)
                    return -1;
            }
            const unsigned short* patches = pointwise ? in + start : columns;
            const int patch_stride = pointwise ? g.input_step : ld;
            // Long dot products with a partial spatial tile can leave the
            // pedantic FP32 GEMM underoccupied. Independent channel groups
            // share the patch matrix and write disjoint FP32 output rows.
            const int group = 64;
            const bool group_channels = compute == CUBLAS_COMPUTE_32F_PEDANTIC && g.k >= 1024 &&
                                        count >= 512 && count % 128 != 0 && g.outch > group && g.outch % group == 0;
            cublasStatus_t status = CUBLAS_STATUS_NOT_SUPPORTED;
            if (group_channels)
            {
                status = cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, count, group, g.k,
                        &alpha, patches, dtype, patch_stride, 0,
                        weights.gpu_data, dtype, g.weight_step, (long long)group * g.weight_step,
                        &beta, sums, CUDA_R_32F, ld, (long long)group * ld,
                        g.outch / group, compute, CUBLAS_GEMM_DEFAULT);
            }
            if (status == CUBLAS_STATUS_ARCH_MISMATCH || status == CUBLAS_STATUS_NOT_SUPPORTED)
            {
                status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, count, g.outch, g.k,
                        &alpha, patches, dtype, patch_stride, weights.gpu_data, dtype, g.weight_step,
                        &beta, sums, CUDA_R_32F, ld, compute, CUBLAS_GEMM_DEFAULT);
            }
            if (status == CUBLAS_STATUS_ARCH_MISMATCH || status == CUBLAS_STATUS_NOT_SUPPORTED)
                break;
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  cublasGemmEx status=%d", (int)status);
                return -1;
            }
            convolution_finish16_kernel<<<blocks, 128, 0, stream>>>(sums, (const float*)bias.gpu_data,
                                                         out, g, bf16, start, count, ld);
            if (convolution_check_launch() != 0)
                return -1;
            start += count;
            if (start == g.n)
                return 0;
        }
    }
    if (input.elemsize == 4u)
    {
        // Keep FP32 input and output precision when the filter or dynamic
        // bias alone is stored in FP16/BF16.
        if (bf16)
            convolution_direct16_kernel<true, false, true><<<grid, 128, 0, stream>>>(input.gpu_data, weights.gpu_data, bias.gpu_data, output.gpu_data, g, weights.elemsize == 4u, bias.elemsize == 4u);
        else
            convolution_direct16_kernel<false, false, true><<<grid, 128, 0, stream>>>(input.gpu_data, weights.gpu_data, bias.gpu_data, output.gpu_data, g, weights.elemsize == 4u, bias.elemsize == 4u);
    }
    else if (bf16)
        convolution_direct16_kernel<true, false><<<grid, 128, 0, stream>>>(in, weights.gpu_data, bias.gpu_data, out, g, weights.elemsize == 4u, bias.elemsize == 4u);
    else if (half_arithmetic)
        convolution_direct16_kernel<false, true><<<grid, 128, 0, stream>>>(in, weights.gpu_data, bias.gpu_data, out, g, weights.elemsize == 4u, bias.elemsize == 4u);
    else
        convolution_direct16_kernel<false, false><<<grid, 128, 0, stream>>>(in, weights.gpu_data, bias.gpu_data, out, g, weights.elemsize == 4u, bias.elemsize == 4u);
    return convolution_check_launch();
}

int Convolution_cuda::convolution_cuda_16bit(const CudaMat& in, const CudaMat& model, const CudaMat& bias, CudaMat& out, CudaCompute& cmd, const Option& options) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    Option opt = options;
    if (!dynamic_weight && (weight_storage == WeightFP16 || weight_storage == WeightBF16))
    {
        opt.use_bf16_storage = weight_storage == WeightBF16;
        opt.use_fp16_storage = weight_storage == WeightFP16;
    }
    if (in.empty() || model.empty() || (!opt.use_bf16_storage && !opt.use_fp16_storage) || in.dims < 1 || in.dims > 4 ||
        (in.elemsize != 2u && in.elemsize != 4u) || (model.elemsize != 4u && model.elemsize != 2u) ||
        (bias_term && (bias.empty() || (bias.elemsize != 4u && bias.elemsize != 2u))))
        return -1;
    const int kw = dynamic_weight ? model.w : kernel_w;
    const int kh = dynamic_weight ? model.h : kernel_h;
    const int oc = dynamic_weight ? model.c : num_output;
    if (kw <= 0 || kh <= 0 || oc <= 0 || stride_w <= 0 || stride_h <= 0 || dilation_w <= 0 || dilation_h <= 0)
        return -1;
    const int k = dynamic_weight ? kw * kh * model.d : weight_data_size / oc;
    const bool vector = !dynamic_weight && in.dims == 1 && kw == 1 && kh == 1 && in.w == k;
    const int w = vector ? 1 : in.w;
    const int inch = vector ? in.w : in.c;
    if (k != (int64_t)kw * kh * inch || (dynamic_weight && (model.dims != 4 || in.dims > 3)) ||
        (!dynamic_weight && (int64_t)k * oc != model.w) ||
        (bias_term && (size_t)bias.w * bias.h * bias.d * bias.c < (size_t)oc))
        return -1;
    int ow = 1, oh = 1, left = 0, top = 0;
    if (!vector && convolution_cuda_compute_output_size(w, in.h, kw, kh, stride_w, stride_h, dilation_w, dilation_h,
            pad_left, pad_right, pad_top, pad_bottom, ow, oh, left, top))
        return -100;
    if (&in == &out || &model == &out || &bias == &out)
        return -1;
    const int dims = vector ? 1 : in.dims == 4 ? 4 : 3;
    if (out.empty() || out.dims != dims || out.w != (vector ? oc : ow) || out.h != oh || out.c != (vector ? 1 : oc) ||
        out.d != in.d || out.elemsize != in.elemsize || out.allocator != opt.blob_cudaallocator ||
        !out.refcount || NCNN_XADD(out.refcount, 0) != 1)
    {
        if (vector)
            out.create(oc, in.elemsize, opt.blob_cudaallocator);
        else if (dims == 4)
            out.create(ow, oh, in.d, oc, in.elemsize, opt.blob_cudaallocator);
        else
            out.create(ow, oh, oc, in.elemsize, opt.blob_cudaallocator);
    }
    if (out.empty())
        return -100;
    const ConvolutionGeometry16 g = {w, in.h, in.d, ow, oh, ow * oh * in.d, k, oc,
        kw, kh, 1, vector ? 1 : stride_w, vector ? 1 : stride_h, 1, dilation_w, dilation_h, 1, left, top, 0,
        vector ? 1 : (int)in.cstep, vector ? 1 : (int)out.cstep, dynamic_weight ? (int)model.cstep : k,
        bias_term ? bias.w * bias.h * bias.d : 1, (int)bias.cstep, activation_type, pad_value,
        activation_params.w > 0 ? activation_params[0] : 0.f, activation_params.w > 1 ? activation_params[1] : 0.f};
    CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
    if (dynamic_weight)
        return execute16(stream, in, model, bias, out, g, 0, allocator, opt);

    cublasHandle_t handle = nullptr;
    const int handle_ret = cmd.get_cublas_handle(handle);
    if (handle_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  get cuBLAS handle returned %d", handle_ret);
        return handle_ret;
    }
    return execute16(stream, in, model, bias, out, g, handle, allocator, opt);
}

int Convolution_cuda::convolution_cuda_dynamic(const std::vector<CudaMat>& inputs, CudaMat& output, CudaCompute& cmd, const Option& opt) const
{
    if (!dynamic_weight || inputs.size() != (bias_term ? 3u : 2u))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  incorrect number of dynamic inputs (%d)", -100);
        return -100;
    }
    const CudaMat& in = inputs[0];
    const CudaMat& weights = inputs[1];
    if (!int8_scale_term && (in.elemsize == 2u || weights.elemsize == 2u || (bias_term && inputs[2].elemsize == 2u)))
        return convolution_cuda_16bit(in, weights, bias_term ? inputs[2] : CudaMat(), output, cmd, opt);
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (in.empty() || weights.empty() || in.dims > 3 || in.elemsize != sizeof(float) || weights.elemsize != sizeof(float)
            || weights.d != in.c || dilation_w <= 0 || dilation_h <= 0 || stride_w <= 0 || stride_h <= 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  invalid dynamic input or weight shape (%d)", -100);
        return -100;
    }

    const CudaMat* bias = bias_term ? &inputs[2] : 0;
    const int bias_plane = bias ? bias->w * bias->h * bias->d : 1;
    if (bias && (bias->empty() || bias->elemsize != sizeof(float) || (size_t)bias_plane * bias->c < (size_t)weights.c))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  invalid dynamic bias (%d)", -100);
        return -100;
    }

    int outw, outh, left, top;
    if (convolution_cuda_compute_output_size(in.w, in.h, weights.w, weights.h, stride_w, stride_h, dilation_w, dilation_h,
                                             pad_left, pad_right, pad_top, pad_bottom, outw, outh, left, top))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  empty dynamic output geometry (%d)", -100);
        return -100;
    }
    output.create(outw, outh, weights.c, sizeof(float), opt.blob_cudaallocator);
    if (output.empty())
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  dynamic output allocation failed (%d)", -100);
        return -100;
    }

    const int total = outw * outh * weights.c;
    convolution_dynamic_kernel<<<(total + 127) / 128, 128, 0, stream>>>(
        static_cast<const float*>(in.gpu_data), static_cast<const float*>(weights.gpu_data),
        bias ? static_cast<const float*>(bias->gpu_data) : 0, static_cast<float*>(output.gpu_data),
        in.w, in.h, in.c, (int)in.cstep, outw, outh, weights.c, (int)output.cstep,
        weights.w, weights.h, (int)weights.cstep, bias_plane, bias ? (int)bias->cstep : 0,
        stride_w, stride_h, dilation_w, dilation_h, left, top, pad_value, activation_type,
        activation_params.w > 0 ? activation_params[0] : 0.f, activation_params.w > 1 ? activation_params[1] : 0.f);
    if (cudaError_t err = cudaGetLastError())
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(err), -1);
        return -1;
    }
    return 0;
}

static bool convolution_cudnn_available()
{
#ifdef _WIN32
    // A missing delay-loaded cuBLASLt DLL can terminate the process before cuDNN returns a status.
    wchar_t dll[32];
    const unsigned int major = (unsigned int)(cudnnGetCudartVersion() / 1000);
    if (std::swprintf(dll, sizeof(dll) / sizeof(dll[0]), L"cublasLt64_%u.dll", major) <= 0)
        return false;
    return GetModuleHandleW(dll) || SearchPathW(nullptr, dll, nullptr, 0, nullptr, nullptr);
#else
    return true;
#endif
}

// Return 1 only when the caller can continue with the native CUDA implementation.
static int convolution_cudnn_check(cudnnStatus_t status, const char* operation)
{
    if (status == CUDNN_STATUS_SUCCESS)
        return 0;

#ifdef CUDNN_STATUS_CATEGORY
    if (CUDNN_STATUS_CATEGORY(status) == CUDNN_STATUS_NOT_SUPPORTED)
#else
    if (status == CUDNN_STATUS_NOT_SUPPORTED || status == CUDNN_STATUS_ARCH_MISMATCH || status == CUDNN_STATUS_RUNTIME_PREREQUISITE_MISSING)
#endif
        return 1;

    NCNN_LOGE("  *  CUDA Convolution forward failed  %s  %s", operation, cudnnGetErrorString(status));
    return -1;
}

// Only host descriptors are cached. The command owns the stream and handle.
struct ConvolutionCudnnPlan
{
    cudnnTensorDescriptor_t x = nullptr;
    cudnnTensorDescriptor_t y = nullptr;
    cudnnTensorDescriptor_t b = nullptr;
    cudnnFilterDescriptor_t filter = nullptr;
    cudnnConvolutionDescriptor_t conv = nullptr;
    cudnnActivationDescriptor_t activation = nullptr;
    int device = -1;
    int w = 0, h = 0, c = 0, m = 0, kernel = 0, relu = 0;
    bool supported = false;

    ~ConvolutionCudnnPlan()
    {
        if (activation) convolution_cudnn_check(cudnnDestroyActivationDescriptor(activation), "destroy activation descriptor");
        if (conv) convolution_cudnn_check(cudnnDestroyConvolutionDescriptor(conv), "destroy convolution descriptor");
        if (filter) convolution_cudnn_check(cudnnDestroyFilterDescriptor(filter), "destroy filter descriptor");
        if (b) convolution_cudnn_check(cudnnDestroyTensorDescriptor(b), "destroy bias descriptor");
        if (y) convolution_cudnn_check(cudnnDestroyTensorDescriptor(y), "destroy output descriptor");
        if (x) convolution_cudnn_check(cudnnDestroyTensorDescriptor(x), "destroy input descriptor");
    }

    int prepare(cudnnHandle_t handle, int index, const CudaMat& input, const CudaMat& output, int k, int act)
    {
        if (device == index && w == input.w && h == input.h && c == input.c && m == output.c && kernel == k && relu == act)
            return supported ? 0 : 1;

        device = -1;
        int result = 0;
        const auto check = [&result](cudnnStatus_t status, const char* operation) {
            result = convolution_cudnn_check(status, operation);
            return result != 0;
        };

        if ((!x && check(cudnnCreateTensorDescriptor(&x), "create input descriptor"))
            || (!y && check(cudnnCreateTensorDescriptor(&y), "create output descriptor"))
            || (!b && check(cudnnCreateTensorDescriptor(&b), "create bias descriptor"))
            || (!filter && check(cudnnCreateFilterDescriptor(&filter), "create filter descriptor"))
            || (!conv && check(cudnnCreateConvolutionDescriptor(&conv), "create convolution descriptor"))
            || (!activation && check(cudnnCreateActivationDescriptor(&activation), "create activation descriptor")))
            return result;

        if (check(cudnnSetTensor4dDescriptor(x, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, input.c, input.h, input.w), "describe input")
            || check(cudnnSetTensor4dDescriptor(y, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, output.c, output.h, output.w), "describe output")
            || check(cudnnSetTensor4dDescriptor(b, CUDNN_TENSOR_NCHW, CUDNN_DATA_FLOAT, 1, output.c, 1, 1), "describe bias")
            || check(cudnnSetFilter4dDescriptor(filter, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NCHW, output.c, input.c, k, k), "describe filter")
            || check(cudnnSetConvolution2dDescriptor(conv, k / 2, k / 2, 2, 2, 1, 1, CUDNN_CROSS_CORRELATION, CUDNN_DATA_FLOAT), "describe convolution")
            || check(cudnnSetConvolutionMathType(conv, CUDNN_FMA_MATH), "disable TF32")
            || check(cudnnSetActivationDescriptor(activation, act ? CUDNN_ACTIVATION_RELU : CUDNN_ACTIVATION_IDENTITY, CUDNN_NOT_PROPAGATE_NAN, 0.), "describe activation"))
            return result;

        size_t bytes = 0;
        const cudnnStatus_t status = cudnnGetConvolutionForwardWorkspaceSize(handle, x, filter, conv, y, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, &bytes);
        result = convolution_cudnn_check(status, "query cuDNN workspace");
        if (result < 0)
            return result;
        supported = result == 0 && bytes == 0;
        device = index;
        w = input.w;
        h = input.h;
        c = input.c;
        m = output.c;
        kernel = k;
        relu = act;
        return supported ? 0 : 1;
    }
};

static int convolution_cudnn_stride2(const CudaMat& input, const CudaMat& weights, const CudaMat& bias,
                                     CudaMat& output, int kernel, int activation, int device, CudaCompute& cmd)
{
    static const bool available = convolution_cudnn_available();
    if (!available)
        return 1;

    cudnnHandle_t handle;
    const int ret = cmd.get_cudnn_handle(handle);
    if (ret != 0)
    {
        if (ret < 0)
            NCNN_LOGE("  *  CUDA Convolution forward failed  get_cudnn_handle returned %d", ret);
        return ret;
    }

    static thread_local ConvolutionCudnnPlan plan;
    const int prepared = plan.prepare(handle, device, input, output, kernel, activation);
    if (prepared != 0)
        return prepared;

    const float one = 1.f;
    const float zero = 0.f;
    const cudnnStatus_t status = cudnnConvolutionBiasActivationForward(handle, &one, plan.x, input.gpu_data,
        plan.filter, weights.gpu_data, plan.conv, CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM, nullptr, 0,
        &zero, plan.y, output.gpu_data, plan.b, bias.gpu_data, plan.activation, plan.y, output.gpu_data);
    const int result = convolution_cudnn_check(status, "cuDNN fused convolution");
    if (result == 1)
        plan.supported = false;
    return result == 0 ? convolution_check_launch() : result;
}

int Convolution_cuda::convolution_cuda(
    const CudaMat& input_blob,
    CudaMat& output_blob,
    CudaCompute& cmd,
    const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blob.empty() || input_blob.elemsize != sizeof(float) || weight_blob.empty() || weight_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  empty or non-FP32 input or weights (%d)", -100);
        return -100;
    }

    const int inw = input_blob.w;
    const int inh = input_blob.dims >= 2 ? input_blob.h : 1;
    const int batch = input_blob.dims == 4 ? input_blob.d : 1;

    if (num_output <= 0 || kernel_w <= 0 || kernel_h <= 0 || stride_w <= 0 || stride_h <= 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  invalid convolution geometry (%d)", -100);
        return -100;
    }

    const int K = weight_data_size / num_output;
    const int inch = K / (kernel_h * kernel_w);
    if (inch <= 0 || K % (kernel_h * kernel_w) != 0 || (input_blob.dims >= 3 && input_blob.c != inch))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  invalid weight shape (%d)", -100);
        return -100;
    }

    if (input_blob.dims == 1 && kernel_w == 1 && kernel_h == 1 && inw == inch)
    {
        // NCNN treats a flattened 1x1 input as an InnerProduct.
        output_blob.create(num_output, sizeof(float), opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  vector output allocation failed (%d)", -100);
            return -100;
        }
        convolution_vector_kernel<<<(num_output + 127) / 128, 128, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<float*>(output_blob.gpu_data),
            inch, num_output, activation_type,
            activation_params.w > 0 ? activation_params[0] : 0.f, activation_params.w > 1 ? activation_params[1] : 0.f);
        if (cudaError_t err = cudaGetLastError())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(err), -1);
            return -1;
        }
        return 0;
    }

    if (input_blob.dims < 3 && inch != 1)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  input channels do not match weights (%d)", -100);
        return -100;
    }

    int outw;
    int outh;
    int effective_pad_left;
    int effective_pad_top;
    int ret = convolution_cuda_compute_output_size(
                  inw, inh,
                  kernel_w, kernel_h,
                  stride_w, stride_h,
                  dilation_w, dilation_h,
                  pad_left, pad_right, pad_top, pad_bottom,
                  outw, outh, effective_pad_left, effective_pad_top);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  empty output geometry (%d)", ret);
        return ret;
    }

    const int N = outw * outh;
    const int M = num_output;

    const int required_dims = input_blob.dims == 4 ? 4 : 3;
    if (output_blob.empty() || output_blob.dims != required_dims || output_blob.w != outw || output_blob.h != outh ||
            (required_dims == 3 && output_blob.c != M) ||
            (required_dims == 4 && (output_blob.d != batch || output_blob.c != M)) ||
            output_blob.elemsize != sizeof(float) || output_blob.allocator != opt.blob_cudaallocator ||
            !output_blob.refcount || NCNN_XADD(output_blob.refcount, 0) != 1)
    {
        if (required_dims == 4)
            output_blob.create(outw, outh, batch, M, sizeof(float), opt.blob_cudaallocator);
        else
            output_blob.create(outw, outh, M, sizeof(float), opt.blob_cudaallocator);
    }
    if (output_blob.empty())
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  output allocation failed (%d)", -100);
        return -100;
    }

    const float alpha = 1.f;
    const float beta = 0.f;
    const int in_cstep = (int)input_blob.cstep;
    const int out_cstep = (int)output_blob.cstep;
    const bool is_1x1s1d1 = kernel_w == 1 && kernel_h == 1 && stride_w == 1 && stride_h == 1 && dilation_w == 1 && dilation_h == 1;
    const bool no_padding = pad_left == 0 && pad_right == 0 && pad_top == 0 && pad_bottom == 0;
    const bool is_3x3 = kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1;
    const bool use_im2col3x3 = is_3x3 && stride_w == stride_h && (stride_w == 1 || stride_w == 2) && inch <= 65535;
    const float param0 = activation_params.w > 0 ? activation_params[0] : 0.f;
    const float param1 = activation_params.w > 1 ? activation_params[1] : 0.f;
    if (input_blob.dims == 3 && use_im2col3x3 && stride_w == 2 && inch == 3 && M % 4 == 0 && M <= 32)
    {
        convolution_rgb3x3s2_kernel<<<dim3((outw + 31) / 32, (outh + 3) / 4, M / 4), dim3(32, 4), 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<float*>(output_blob.gpu_data),
            inw, inh, outw, outh, in_cstep, out_cstep, effective_pad_left, effective_pad_top, pad_value, activation_type, param0, param1);
        if (cudaError_t err = cudaGetLastError())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(err), -1);
            return -1;
        }
        return 0;
    }

    // Offline selection on SM 8.9. Replay removes the library dispatch cost
    // that makes small, fused kernels faster for individual submissions.
    const bool sm89 = cudadev && cudadev->info.hw_compute_capability_major() == 8 && cudadev->info.hw_compute_capability_minor() == 9;
    const bool small_projection = input_blob.dims == 3 && kernel_w == 1 && kernel_h == 1 && no_padding
                                  && M <= 512 && K <= 512 && (int64_t)M * N * K <= 32 * 1024 * 1024;
    const bool dense_projection = sm89 && small_projection && is_1x1s1d1 && K >= 128 && M >= 64 && K % 16 == 0 && M % 16 == 0 && N >= 256;
    // Strict FP32, symmetric zero padding and a contiguous NCHW layout.
    const bool downsample = sm89 && input_blob.dims == 3 && bias_term && (activation_type == 0 || activation_type == 1)
        && stride_w == 2 && stride_h == 2 && dilation_w == 1 && dilation_h == 1 && kernel_w == kernel_h
        && pad_value == 0.f && pad_left == kernel_w / 2 && pad_right == pad_left && pad_top == pad_left && pad_bottom == pad_left
        && input_blob.cstep == (size_t)inw * inh && output_blob.cstep == (size_t)N
        && ((kernel_w == 7 && inch == 3 && M >= 32 && M <= 128 && M % 32 == 0 && N >= 56 * 56)
            || (kernel_w == 3 && (inch == 16 || inch == 32) && M == 2 * inch && N >= 64 * 64));
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    if (dense_projection || downsample)
    {
        const cudaError_t err = cudaStreamIsCapturing(stream, &capture);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  query stream capture  %s", cudaGetErrorString(err));
            return -1;
        }
    }
    if (downsample && capture == cudaStreamCaptureStatusActive)
    {
        const int result = convolution_cudnn_stride2(input_blob, weight_blob, bias_blob, output_blob, kernel_w, activation_type, cudadev->info.device_index(), cmd);
        if (result != 1)
            return result;
    }

    const bool im2col_bias = use_im2col3x3 && bias_term && activation_type == 0 && batch == 1;

    // Small pointwise convolutions can finish the projection and activation in one launch.
    if (small_projection && !(dense_projection && capture == cudaStreamCaptureStatusActive))
    {
        const float* input = static_cast<const float*>(input_blob.gpu_data);
        const float* weights = static_cast<const float*>(weight_blob.gpu_data);
        const float* bias = bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0;
        float* output = static_cast<float*>(output_blob.gpu_data);

        // Each 64x32 tile replaces four 32x16 blocks. Keep the smaller blocks
        // when even the original grid has less than one full block per SM.
        if (is_1x1s1d1 && K % 16 == 0 && M >= 32 && M % 16 == 0 && cudadev
            && (int64_t)M * N >= 32 * 16 * cudadev->info.hw_multiprocessor_count()
            && (in_cstep | out_cstep) % 4 == 0
            && (reinterpret_cast<size_t>(input) | reinterpret_cast<size_t>(weights) | reinterpret_cast<size_t>(output)) % alignof(float4) == 0)
        {
            const dim3 threads_per_block(16, 8);
            const dim3 blocks_per_grid((N - 1) / 64 + 1, (M - 1) / 32 + 1);
            convolution_pointwise_tiled_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, weights, bias, output, N, inch, M, in_cstep, out_cstep, activation_type, param0, param1);
            return convolution_check_launch();
        }

        const dim3 threads_per_block(32, 8);
        const dim3 blocks_per_grid((N - 1) / 32 + 1, (M - 1) / 16 + 1);
        convolution_pointwise_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            input, weights, bias, output, inw, outw, N, inch, M, in_cstep, out_cstep,
            stride_w, stride_h, activation_type, param0, param1);
        return convolution_check_launch();
    }

    const bool small_winograd = (N >= 144 && N <= 256 && inch >= 256 && M >= 256)
                               || (N >= 512 && N < 1024 && inch >= 128 && M >= 128);
    const bool use_winograd = is_3x3 && stride_w == 1 && stride_h == 1 && inch >= 16 && M >= 16 && (N >= 1024 || small_winograd);
    // Four-wide tiles reduce the batched GEMM work on small, channel-heavy maps.
    const bool dense_winograd = N >= 1024 && N <= 4096 && inch >= 64 && M >= 64;
    const bool use_winograd43 = use_winograd && (N >= 8192 || small_winograd || dense_winograd);
    const int tile = use_winograd43 ? 4 : 2;
    const int transforms = use_winograd43 ? 36 : 16;
    const int winograd_block_w = (outw + tile - 1) / tile;
    const int winograd_block_h = (outh + tile - 1) / tile;
    // Align the GEMM leading dimension on small, channel-heavy feature maps.
    const int blocks = winograd_block_w * winograd_block_h;
    const int winograd_block_count = small_winograd ? (blocks + 15) / 16 * 16 : blocks;
    const int winograd_input_size = transforms * inch * winograd_block_count;
    const int winograd_output_size = transforms * M * winograd_block_count;
    const int winograd_weight_size = transforms * M * inch;

    cublasHandle_t handle = nullptr;
    const int handle_ret = cmd.get_cublas_handle(handle);
    if (handle_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed  get cuBLAS handle returned %d", handle_ret);
        return handle_ret;
    }
    CudaAllocator* allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
    CudaMat input_workspace, output_workspace;
    CudaMat transformed_weights;

    if (use_winograd)
    {
        // Only cache publication is shared. Each submitting stream owns its cuBLAS state.
        {
            MutexLockGuard guard(winograd_mutex);
            CudaMat& cache = use_winograd43 ? winograd43_weight_blob : winograd_weight_blob;
            cudaEvent_t& ready = use_winograd43 ? winograd43_ready : winograd_ready;
            if (!ready)
            {
                const cudaError_t err = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA Convolution forward failed  cudaEventCreateWithFlags failed  %s", cudaGetErrorString(err));
                    return -1;
                }
            }
            if (cache.empty() || cache.elemsize != sizeof(float) ||
                    cache.total() != winograd_weight_size)
            {
                const auto transform = [this, &cache, ready, winograd_weight_size, use_winograd43, stream, inch, M]() -> int {
                    CudaMat transformed;
                    // Persistent cache is independent of the transfer and compute allocators.
                    transformed.create(winograd_weight_size, sizeof(float));
                    if (transformed.empty())
                    {
                        NCNN_LOGE("  *  CUDA Convolution forward failed  Winograd weight allocation failed (%d)", -100);
                        return -100;
                    }

                    const int total = winograd_weight_size;
                    if (use_winograd43)
                    {
                        convolution_winograd43_weight_kernel<<<(M * inch + 255) / 256, 256, 0, stream>>>(
                            static_cast<const float*>(weight_blob.gpu_data), static_cast<float*>(transformed.gpu_data), M * inch);
                    }
                    else
                    {
                        convolution_winograd23_weight_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                            static_cast<const float*>(weight_blob.gpu_data),
                            static_cast<float*>(transformed.gpu_data),
                            inch, M);
                    }
                    const cudaError_t launch = cudaGetLastError();
                    if (launch != cudaSuccess)
                    {
                        NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(launch), -1);
                        return -1;
                    }
                    const cudaError_t err = cudaEventRecord(ready, stream);
                    if (err != cudaSuccess)
                    {
                        NCNN_LOGE("  *  CUDA Convolution forward failed  cudaEventRecord failed  %s", cudaGetErrorString(err));
                        return -1;
                    }
                    cache = transformed;
                    return 0;
                };
                // A discarded capture cannot publish a ready event or a transformed weight.
                if (cmd.defer_initialization([this, &cache, winograd_weight_size, transform]() -> int {
                        MutexLockGuard init_guard(winograd_mutex);
                        if (!cache.empty() && cache.elemsize == sizeof(float) && cache.total() == winograd_weight_size)
                            return 0;
                        return transform();
                    }))
                    return 0;

                const int init_ret = transform();
                if (init_ret != 0)
                    return init_ret;
            }
            else
            {
                const int wait_ret = cmd.wait_for_event(ready);
                if (wait_ret != 0)
                {
                    NCNN_LOGE("  *  CUDA Convolution forward failed  wait_for_event returned %d", wait_ret);
                    return wait_ret;
                }
            }
            transformed_weights = cache;
        }

        input_workspace.create(winograd_input_size, sizeof(float), allocator);
        output_workspace.create(winograd_output_size, sizeof(float), allocator);
        if (input_workspace.empty() || output_workspace.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  Winograd workspace allocation failed (%d)", -100);
            return -100;
        }
    }
    else if (!is_1x1s1d1 || !no_padding)
    {
        input_workspace.create(N, K, sizeof(float), allocator);
        if (input_workspace.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  im2col workspace allocation failed (%d)", -100);
            return -100;
        }
    }

    const float* input_data = static_cast<const float*>(input_blob.gpu_data);
    float* output_data = static_cast<float*>(output_blob.gpu_data);

    for (int b = 0; b < batch; b++)
    {
        // Depth planes are contiguous within a channel. cstep already includes depth.
        const float* input_b = input_data + (size_t)b * inw * inh;
        float* output_b = output_data + (size_t)b * N;

        if (use_winograd)
        {
            const int input_total = inch * winograd_block_count;
            if (use_winograd43)
            {
                convolution_winograd43_input_kernel<<<(input_total + 127) / 128, 128, 0, stream>>>(
                    input_b, static_cast<float*>(input_workspace.gpu_data), inw, inh, in_cstep, inch,
                    winograd_block_count, winograd_block_w, effective_pad_left, effective_pad_top, pad_value);
            }
            else
            {
                convolution_winograd23_input_kernel<<<(input_total + 255) / 256, 256, 0, stream>>>(
                    input_b,
                    static_cast<float*>(input_workspace.gpu_data),
                    inch, inh, inw, in_cstep,
                    outh, outw,
                    effective_pad_top, effective_pad_left,
                    winograd_block_count,
                    winograd_block_w,
                    pad_value);
            }
            if (cudaError_t err = cudaGetLastError())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(err), -1);
                return -1;
            }

            const float alpha = 1.f;
            const float beta = 0.f;
            const cublasStatus_t gemm_status = cublasSgemmStridedBatched(
                                                   handle,
                                                   CUBLAS_OP_N, CUBLAS_OP_N,
                                                   winograd_block_count, M, inch,
                                                   &alpha,
                                                   static_cast<const float*>(input_workspace.gpu_data), winograd_block_count,
                                                   (long long)inch * winograd_block_count,
                                                   static_cast<const float*>(transformed_weights.gpu_data), inch,
                                                   (long long)M * inch,
                                                   &beta,
                                                   static_cast<float*>(output_workspace.gpu_data), winograd_block_count,
                                                   (long long)M * winograd_block_count,
                                                   transforms);
            if (gemm_status != CUBLAS_STATUS_SUCCESS)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  Winograd cublasSgemmStridedBatched returned %d", (int)gemm_status);
                return -233;
            }

            const int output_total = M * winograd_block_count;
            if (use_winograd43)
            {
                convolution_winograd43_output_kernel<<<(output_total + 127) / 128, 128, 0, stream>>>(
                    static_cast<const float*>(output_workspace.gpu_data), bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
                    output_b, outw, outh, out_cstep, M, winograd_block_count, winograd_block_w, activation_type, param0, param1);
            }
            else
            {
                convolution_winograd23_output_kernel<<<(output_total + 255) / 256, 256, 0, stream>>>(
                    static_cast<const float*>(output_workspace.gpu_data),
                    bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
                    output_b,
                    M, outh, outw, out_cstep,
                    winograd_block_count,
                    winograd_block_w,
                    bias_term, activation_type,
                    param0, param1);
            }
            if (cudaError_t err = cudaGetLastError())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(err), -1);
                return -1;
            }

            continue;
        }

        const float* col_data = input_b;
        int col_ld = in_cstep;
        if (!is_1x1s1d1 || !no_padding)
        {
            if (use_im2col3x3)
            {
                convolution_im2col3x3_kernel<<<dim3((N + 127) / 128, inch), 128, 0, stream>>>(
                    input_b, static_cast<float*>(input_workspace.gpu_data), inw, inh, in_cstep,
                    outw, N, stride_w, effective_pad_left, effective_pad_top, pad_value,
                    im2col_bias ? static_cast<const float*>(bias_blob.gpu_data) : 0, output_b, M, out_cstep);
            }
            else
            {
                const dim3 block(32, 16);
                const dim3 grid((N + 255) / 256, (K + 15) / 16);
                convolution_im2col_vec4_kernel<<<grid, block, 0, stream>>>(
                    input_b,
                    static_cast<float*>(input_workspace.gpu_data),
                    inch, inh, inw, in_cstep,
                    outh, outw,
                    kernel_h, kernel_w,
                    stride_h, stride_w,
                    dilation_h, dilation_w,
                    effective_pad_top, effective_pad_left,
                    K, N, pad_value);
            }

            if (cudaError_t err = cudaGetLastError())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(err), -1);
                return -1;
            }

            col_data = static_cast<const float*>(input_workspace.gpu_data);
            col_ld = N;
        }

        const cublasStatus_t status = cublasSgemm(
                                          handle,
                                          CUBLAS_OP_N, CUBLAS_OP_N,
                                          N, M, K,
                                          &alpha,
                                          col_data, col_ld,
                                          static_cast<const float*>(weight_blob.gpu_data), K,
                                          im2col_bias ? &alpha : &beta,
                                          output_b, out_cstep);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  cublasSgemm returned %d", (int)status);
            return -233;
        }
    }

    if (!use_winograd && !im2col_bias && (bias_term || activation_type != 0))
    {
        const int total = M * N * batch;
        const int threads = 256;
        convolution_bias_activation_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            output_data,
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
            M, outh * batch, outw, out_cstep,
            bias_term, activation_type,
            param0, param1);

        if (cudaError_t err = cudaGetLastError())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed  %s (%d)", cudaGetErrorString(err), -1);
            return -1;
        }
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
