// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution_cuda.h"

#if NCNN_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ncnn {

void* convolution_cuda_create_cublas_handle()
{
    if (cudaSetDevice(0) != cudaSuccess)
        return 0;

    cublasHandle_t handle = 0;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
        return 0;
    if (cublasSetStream(handle, 0) != CUBLAS_STATUS_SUCCESS)
    {
        cublasDestroy(handle);
        return 0;
    }
    return (void*)handle;
}

void convolution_cuda_destroy_cublas_handle(void* handle)
{
    if (handle)
        cublasDestroy((cublasHandle_t)handle);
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

// Each block computes 16 channels at 32 output positions. Reuse the input
// and weight tiles across channels and positions, then finish bias and
// activation before writing the output (including strided projections).
static __global__ void convolution_cuda_pointwise_kernel(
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



static __global__ void convolution_cuda_rgb3x3s2_kernel(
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
static __global__ void convolution_cuda_im2col3x3_kernel(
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

__global__ void convolution_cuda_im2col_vec4_kernel(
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
    if ((N & 7) == 0 && n0 + 7 < N)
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

static __global__ void convolution_cuda_winograd43_weight_kernel(const float* weights, float* transformed, int channels)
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

static __global__ void convolution_cuda_winograd43_input_kernel(const float* input, float* transformed, int inw, int inh,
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

static __global__ void convolution_cuda_winograd43_output_kernel(const float* transformed, const float* bias, float* output,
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

__global__ void convolution_cuda_winograd23_weight_kernel(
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

__global__ void convolution_cuda_winograd23_input_kernel(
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

__global__ void convolution_cuda_winograd23_output_kernel(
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

__global__ void convolution_cuda_bias_activation_kernel(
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

static __global__ void convolution_cuda_vector_kernel(const float* input, const float* weights, const float* bias, float* output,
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

static __global__ void convolution_cuda_dynamic_kernel(const float* input, const float* weights, const float* bias, float* output,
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

int Convolution_cuda::forward_dynamic(const std::vector<CudaMat>& inputs, CudaMat& output, const Option& opt) const
{
    if (!dynamic_weight || inputs.size() != (bias_term ? 3u : 2u))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: incorrect number of dynamic inputs (%d)", -100);
        return -100;
    }
    const CudaMat& in = inputs[0];
    const CudaMat& weights = inputs[1];
    if (in.empty() || weights.empty() || in.dims > 3 || in.elemsize != sizeof(float) || weights.elemsize != sizeof(float)
            || weights.d != in.c || dilation_w <= 0 || dilation_h <= 0 || stride_w <= 0 || stride_h <= 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: invalid dynamic input or weight shape (%d)", -100);
        return -100;
    }

    const CudaMat* bias = bias_term ? &inputs[2] : 0;
    const int bias_plane = bias ? bias->w * bias->h * bias->d : 1;
    if (bias && (bias->empty() || bias->elemsize != sizeof(float) || (size_t)bias_plane * bias->c < (size_t)weights.c))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: invalid dynamic bias (%d)", -100);
        return -100;
    }

    int outw, outh, left, top;
    if (convolution_cuda_compute_output_size(in.w, in.h, weights.w, weights.h, stride_w, stride_h, dilation_w, dilation_h,
                                             pad_left, pad_right, pad_top, pad_bottom, outw, outh, left, top))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: empty dynamic output geometry (%d)", -100);
        return -100;
    }
    output.create(outw, outh, weights.c, sizeof(float), opt.blob_cudaallocator);
    if (output.empty())
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: dynamic output allocation failed (%d)", -100);
        return -100;
    }

    const int total = outw * outh * weights.c;
    convolution_cuda_dynamic_kernel<<<(total + 127) / 128, 128>>>(
        static_cast<const float*>(in.gpu_data), static_cast<const float*>(weights.gpu_data),
        bias ? static_cast<const float*>(bias->gpu_data) : 0, static_cast<float*>(output.gpu_data),
        in.w, in.h, in.c, (int)in.cstep, outw, outh, weights.c, (int)output.cstep,
        weights.w, weights.h, (int)weights.cstep, bias_plane, bias ? (int)bias->cstep : 0,
        stride_w, stride_h, dilation_w, dilation_h, left, top, pad_value, activation_type,
        activation_params.w > 0 ? activation_params[0] : 0.f, activation_params.w > 1 ? activation_params[1] : 0.f);
    if (cudaError_t err = cudaGetLastError())
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
        return -1;
    }
    return 0;
}

int Convolution_cuda::Convolution_cuda_forward(
    const CudaMat& input_blob,
    CudaMat& output_blob,
    const Option& opt) const
{
    if (input_blob.empty() || input_blob.elemsize != sizeof(float) || weight_blob.empty() || weight_blob.elemsize != sizeof(float))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: empty or non-FP32 input or weights (%d)", -100);
        return -100;
    }

    const int inw = input_blob.w;
    const int inh = input_blob.dims >= 2 ? input_blob.h : 1;
    const int batch = input_blob.dims == 4 ? input_blob.d : 1;

    if (num_output <= 0 || kernel_w <= 0 || kernel_h <= 0 || stride_w <= 0 || stride_h <= 0)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: invalid convolution geometry (%d)", -100);
        return -100;
    }

    const int K = weight_data_size / num_output;
    const int inch = K / (kernel_h * kernel_w);
    if (inch <= 0 || K % (kernel_h * kernel_w) != 0 || (input_blob.dims >= 3 && input_blob.c != inch))
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: invalid weight shape (%d)", -100);
        return -100;
    }

    if (input_blob.dims == 1 && kernel_w == 1 && kernel_h == 1 && inw == inch)
    {
        // NCNN treats a flattened 1x1 input as an InnerProduct.
        output_blob.create(num_output, sizeof(float), opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed: vector output allocation failed (%d)", -100);
            return -100;
        }
        convolution_cuda_vector_kernel<<<(num_output + 127) / 128, 128>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<float*>(output_blob.gpu_data),
            inch, num_output, activation_type,
            activation_params.w > 0 ? activation_params[0] : 0.f, activation_params.w > 1 ? activation_params[1] : 0.f);
        if (cudaError_t err = cudaGetLastError())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
            return -1;
        }
        return 0;
    }

    if (input_blob.dims < 3 && inch != 1)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: input channels do not match weights (%d)", -100);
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
        NCNN_LOGE("  *  CUDA Convolution forward failed: empty output geometry (%d)", ret);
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
        NCNN_LOGE("  *  CUDA Convolution forward failed: output allocation failed (%d)", -100);
        return -100;
    }

    cublasHandle_t handle = (cublasHandle_t)cublas_handle;
    if (!handle)
    {
        NCNN_LOGE("  *  CUDA Convolution forward failed: missing cuBLAS handle (%d)", -233);
        return -233;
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
        convolution_cuda_rgb3x3s2_kernel<<<dim3((outw + 31) / 32, (outh + 3) / 4, M / 4), dim3(32, 4)>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<float*>(output_blob.gpu_data),
            inw, inh, outw, outh, in_cstep, out_cstep, effective_pad_left, effective_pad_top, pad_value, activation_type, param0, param1);
        if (cudaError_t err = cudaGetLastError())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
            return -1;
        }
        return 0;
    }

    const bool im2col_bias = use_im2col3x3 && bias_term && activation_type == 0 && batch == 1;

    // Small pointwise convolutions can finish the projection and activation in one launch.
    if (input_blob.dims == 3 && kernel_w == 1 && kernel_h == 1 && no_padding && M <= 512 && K <= 512 && (int64_t)M * N * K <= 32 * 1024 * 1024)
    {
        convolution_cuda_pointwise_kernel<<<dim3((N + 31) / 32, (M + 15) / 16), dim3(32, 8)>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<float*>(output_blob.gpu_data),
            inw, outw, N, inch, M, in_cstep, out_cstep, stride_w, stride_h, activation_type, param0, param1);
        if (cudaError_t err = cudaGetLastError())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
            return -1;
        }
        return 0;
    }

    const bool small_winograd = (N >= 144 && N <= 256 && inch >= 256 && M >= 256)
                               || (N >= 512 && N < 1024 && inch >= 128 && M >= 128);
    const bool use_winograd = is_3x3 && stride_w == 1 && stride_h == 1 && inch >= 16 && M >= 16 && (N >= 1024 || small_winograd);
    const bool use_winograd43 = use_winograd && N >= 8192;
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

    // The cached weights and unpooled scratch are shared by calls to this layer.
    // Their GPU accesses are ordered on the same legacy stream as pool allocation/free.
    MutexLockGuard guard(forward_mutex);
    CudaMat& transformed_weights = use_winograd43 ? winograd43_weight_blob : winograd_weight_blob;
    CudaMat local_input_workspace;
    CudaMat local_output_workspace;
    CudaMat& input_workspace = opt.workspace_cudaallocator ? local_input_workspace : workspace_blob;
    CudaMat& output_workspace = opt.workspace_cudaallocator ? local_output_workspace : winograd_output_blob;

    if (use_winograd)
    {
        if (transformed_weights.empty() || transformed_weights.elemsize != sizeof(float) ||
                transformed_weights.total() != winograd_weight_size)
        {
            CudaMat transformed;
            transformed.create(winograd_weight_size, sizeof(float));
            if (transformed.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed: Winograd weight allocation failed (%d)", -100);
                return -100;
            }

            const int total = winograd_weight_size;
            if (use_winograd43)
            {
                convolution_cuda_winograd43_weight_kernel<<<(M * inch + 255) / 256, 256>>>(
                    static_cast<const float*>(weight_blob.gpu_data), static_cast<float*>(transformed.gpu_data), M * inch);
            }
            else
            {
                convolution_cuda_winograd23_weight_kernel<<<(total + 255) / 256, 256>>>(
                    static_cast<const float*>(weight_blob.gpu_data),
                    static_cast<float*>(transformed.gpu_data),
                    inch, M);
            }
            const cudaError_t launch = cudaGetLastError();
            if (launch != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(launch), -1);
                return -1;
            }
            transformed_weights = transformed;
        }

        if (input_workspace.empty() || input_workspace.elemsize != sizeof(float) || input_workspace.total() != winograd_input_size)
        {
            input_workspace.create(winograd_input_size, sizeof(float), opt.workspace_cudaallocator);
        }
        if (output_workspace.empty() || output_workspace.elemsize != sizeof(float) || output_workspace.total() != winograd_output_size)
        {
            output_workspace.create(winograd_output_size, sizeof(float), opt.workspace_cudaallocator);
        }
        if (input_workspace.empty() || output_workspace.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed: Winograd workspace allocation failed (%d)", -100);
            return -100;
        }
    }
    else if (!is_1x1s1d1 || !no_padding)
    {
        if (input_workspace.empty() || input_workspace.dims != 2 || input_workspace.w != N || input_workspace.h != K || input_workspace.elemsize != sizeof(float))
        {
            input_workspace.create(N, K, sizeof(float), opt.workspace_cudaallocator);
        }
        if (input_workspace.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed: im2col workspace allocation failed (%d)", -100);
            return -100;
        }
    }

    const float* input_data = static_cast<const float*>(input_blob.gpu_data);
    float* output_data = static_cast<float*>(output_blob.gpu_data);

    for (int b = 0; b < batch; b++)
    {
        const float* input_b = input_data + (size_t)b * inch * in_cstep;
        float* output_b = output_data + (size_t)b * M * out_cstep;

        if (use_winograd)
        {
            const int input_total = inch * winograd_block_count;
            if (use_winograd43)
            {
                convolution_cuda_winograd43_input_kernel<<<(input_total + 127) / 128, 128>>>(
                    input_b, static_cast<float*>(input_workspace.gpu_data), inw, inh, in_cstep, inch,
                    winograd_block_count, winograd_block_w, effective_pad_left, effective_pad_top, pad_value);
            }
            else
            {
                convolution_cuda_winograd23_input_kernel<<<(input_total + 255) / 256, 256>>>(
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
                NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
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
                NCNN_LOGE("  *  CUDA Convolution forward failed: cuBLAS Winograd GEMM failed (%d)", -233);
                return -233;
            }

            const int output_total = M * winograd_block_count;
            if (use_winograd43)
            {
                convolution_cuda_winograd43_output_kernel<<<(output_total + 127) / 128, 128>>>(
                    static_cast<const float*>(output_workspace.gpu_data), bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
                    output_b, outw, outh, out_cstep, M, winograd_block_count, winograd_block_w, activation_type, param0, param1);
            }
            else
            {
                convolution_cuda_winograd23_output_kernel<<<(output_total + 255) / 256, 256>>>(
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
                NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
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
                convolution_cuda_im2col3x3_kernel<<<dim3((N + 127) / 128, inch), 128>>>(
                    input_b, static_cast<float*>(input_workspace.gpu_data), inw, inh, in_cstep,
                    outw, N, stride_w, effective_pad_left, effective_pad_top, pad_value,
                    im2col_bias ? static_cast<const float*>(bias_blob.gpu_data) : 0, output_b, M, out_cstep);
            }
            else
            {
                const dim3 block(32, 16);
                const dim3 grid((N + 255) / 256, (K + 15) / 16);
                convolution_cuda_im2col_vec4_kernel<<<grid, block>>>(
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
                NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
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
            NCNN_LOGE("  *  CUDA Convolution forward failed: cuBLAS GEMM failed (%d)", -233);
            return -233;
        }
    }

    if (!use_winograd && !im2col_bias && (bias_term || activation_type != 0))
    {
        const int total = M * N * batch;
        const int threads = 256;
        convolution_cuda_bias_activation_kernel<<<(total + threads - 1) / threads, threads>>>(
            output_data,
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
            M, outh, outw, out_cstep,
            bias_term, activation_type,
            param0, param1);

        if (cudaError_t err = cudaGetLastError())
        {
            NCNN_LOGE("  *  CUDA Convolution forward failed: %s (%d)", cudaGetErrorString(err), -1);
            return -1;
        }
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
