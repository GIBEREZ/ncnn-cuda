// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise_cuda.h"
#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>


namespace ncnn {

static __device__ __forceinline__ float convolutiondepthwise_activation(float v, int activation_type, float param0, float param1)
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

int convolutiondepthwise_prepare_weights16(const Mat& weights, Mat& packed, bool bf16)
{
    // Convert only the logical vector. The host FP16 intrinsic matches the
    // previous device rounding and preserves ModelBin's expanded subnormals.
    Mat staging(weights.w, (size_t)2u);
    if (staging.empty())
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise upload_model failed  weight conversion allocation failed");
        return -100;
    }
    const float* source = weights;
    unsigned short* dest = staging;
    for (int i = 0; i < weights.w; i++)
        dest[i] = bf16 ? float32_to_bfloat16(source[i]) : __half_as_ushort(__float2half_rn(source[i]));

    packed = staging;
    return 0;
}

struct DepthwiseFloatParams
{
    int inw, inh, outw, outh, inch_per_group, outch_per_group;
    int kw, kh, sw, sh, dw, dh, left, top;
    size_t in_step, out_step, weight_step, bias_step;
    int bias_plane, activation;
    float pad, param0, param1;
    bool weight_float, bias_float;
};

// A 16x4 block produces a 16x4 spatial tile for four output channels.
// Each half warp stages one input plane and one filter, then computes four
// rows of one output channel. All lanes participate even on partial tiles.
template<int Stride, bool BF16, typename T>
static __global__ void convolutiondepthwise_group3x3_kernel(const T* input, const T* weights, const float* bias,
                                                           T* output, DepthwiseFloatParams p)
{
    constexpr int width = 15 * Stride + 3;
    constexpr int height = 3 * Stride + 3;
    __shared__ float pixels[4][height][width];
    __shared__ float filters[4][36];

    const int x = threadIdx.x;
    const int lane = threadIdx.y;
    const int ox = blockIdx.x * 16 + x;
    const int oy = blockIdx.y * 4;
    const int oc = blockIdx.z * 4 + lane;
    const int ic = (oc - lane) / p.outch_per_group * p.inch_per_group + lane;
    const int ix = (ox - x) * Stride - p.left + x;
    const int iy = oy * Stride - p.top;
    const float initial = bias ? bias[oc] : 0.f;
    float sums[4] = {initial, initial, initial, initial};

    for (int base = 0; base < p.inch_per_group; base += 4)
    {
        const T* filter = weights + oc * p.weight_step + (size_t)base * 9;
#pragma unroll
        for (int k = 0; k < 36; k += 16)
        {
            if (x + k < 36)
            {
                const T w = filter[x + k];
                if constexpr (sizeof(T) == sizeof(float))
                    filters[lane][x + k] = w;
                else
                    filters[lane][x + k] = unpack16(w, BF16);
            }
        }

        const T* src = input + (ic + base) * p.in_step;
#pragma unroll
        for (int col = 0; col < width; col += 16)
        {
            if (x + col >= width)
                continue;
#pragma unroll
            for (int row = 0; row < height; row++)
            {
                float v = p.pad;
                if ((unsigned)(ix + col) < (unsigned)p.inw && (unsigned)(iy + row) < (unsigned)p.inh)
                {
                    const T a = src[(size_t)(iy + row) * p.inw + (ix + col)];
                    if constexpr (sizeof(T) == sizeof(float))
                        v = a;
                    else
                        v = unpack16(a, BF16);
                }
                pixels[lane][row][x + col] = v;
            }
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < 36; k++)
        {
            const float w = filters[lane][k];
#pragma unroll
            for (int r = 0; r < 4; r++)
                sums[r] = fmaf(pixels[k / 9][r * Stride + k % 9 / 3][x * Stride + k % 3], w, sums[r]);
        }
        __syncthreads();
    }

    if (ox >= p.outw)
        return;
#pragma unroll
    for (int r = 0; r < 4; r++)
    {
        if (oy + r < p.outh)
        {
            const size_t i = oc * p.out_step + (size_t)(oy + r) * p.outw + ox;
            const float v = convolutiondepthwise_activation(sums[r], p.activation, p.param0, p.param1);
            if constexpr (sizeof(T) == sizeof(float))
                output[i] = v;
            else
                output[i] = pack16(v, BF16);
        }
    }
}

template<bool BF16, typename T>
static void launch_group3x3(const T* input, const T* weights, const float* bias, T* output, int outch, const DepthwiseFloatParams& p, cudaStream_t stream)
{
    const dim3 threads_per_block(16, 4);
    const dim3 blocks_per_grid((p.outw - 1) / 16 + 1, (p.outh - 1) / 4 + 1, outch / 4);
    if (p.sw == 1)
        convolutiondepthwise_group3x3_kernel<1, BF16><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, weights, bias, output, p);
    else
        convolutiondepthwise_group3x3_kernel<2, BF16><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, weights, bias, output, p);
}

// One thread computes two adjacent output rows. The overlapping input rows
// are widened once and feed both accumulators in kernel-row order.
template<int K, int Stride, bool BF16>
static __global__ void convolutiondepthwise_rows16_kernel(const unsigned short* input, const unsigned short* weights,
                                                         const float* bias, unsigned short* output, DepthwiseFloatParams p)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= p.outw || y >= p.outh)
        return;

    const int q = blockIdx.z;
    const int x0 = x * Stride - p.left;
    const int y0 = y * Stride - p.top;
    const unsigned short* src = input + q * p.in_step;
    const unsigned short* filter = weights + q * p.weight_step;
    float first = bias ? bias[q] : 0.f;
    float second = first;

#pragma unroll
    for (int r = 0; r < K + Stride; r++)
    {
        const int iy = y0 + r;
#pragma unroll
        for (int k = 0; k < K; k++)
        {
            const int ix = x0 + k;
            const float v = (unsigned)iy < (unsigned)p.inh && (unsigned)ix < (unsigned)p.inw
                                ? unpack16(src[(size_t)iy * p.inw + ix], BF16) : p.pad;
            if (r < K)
                first = fmaf(v, unpack16(filter[r * K + k], BF16), first);
            if (r >= Stride)
                second = fmaf(v, unpack16(filter[(r - Stride) * K + k], BF16), second);
        }
    }

    unsigned short* dst = output + q * p.out_step + (size_t)y * p.outw + x;
    dst[0] = pack16(convolutiondepthwise_activation(first, p.activation, p.param0, p.param1), BF16);
    if (y + 1 < p.outh)
        dst[p.outw] = pack16(convolutiondepthwise_activation(second, p.activation, p.param0, p.param1), BF16);
}

template<bool BF16, bool HalfProduct, typename T>
static __global__ void convolutiondepthwise_depthwise16_kernel(const T* input, const void* weights, const void* bias,
                                                              T* output, int outch, DepthwiseFloatParams p)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= p.outw * p.outh)
        return;
    const int x0 = pos % p.outw * p.sw - p.left;
    const int y0 = pos / p.outw * p.sh - p.top;
    for (int oc = blockIdx.y; oc < outch; oc += gridDim.y)
    {
        float sum = 0.f;
        if (bias)
        {
            const size_t i = oc / p.bias_plane * p.bias_step + oc % p.bias_plane;
            sum = p.bias_float ? ((const float*)bias)[i] : unpack16(((const unsigned short*)bias)[i], BF16);
        }
        const int group = oc / p.outch_per_group;
        for (int ic = 0; ic < p.inch_per_group; ic++)
        {
            const T* plane = input + (group * p.inch_per_group + ic) * p.in_step;
            size_t k = oc * p.weight_step + (size_t)ic * p.kw * p.kh;
            for (int ky = 0; ky < p.kh; ky++)
            {
                const int iy = y0 + ky * p.dh;
                for (int kx = 0; kx < p.kw; kx++, k++)
                {
                    const int ix = x0 + kx * p.dw;
                    float a = p.pad;
                    if ((unsigned)iy < (unsigned)p.inh && (unsigned)ix < (unsigned)p.inw)
                    {
                        const T value = plane[(size_t)iy * p.inw + ix];
                        if constexpr (sizeof(T) == sizeof(float))
                            a = value;
                        else
                            a = unpack16(value, BF16);
                    }
                    const float b = p.weight_float ? ((const float*)weights)[k] : unpack16(((const unsigned short*)weights)[k], BF16);
                    if (HalfProduct)
                        sum += __half2float(__hmul(__float2half_rn(a), __float2half_rn(b)));
                    else
                        sum = fmaf(a, b, sum);
                }
            }
        }
        const float value = convolutiondepthwise_activation(sum, p.activation, p.param0, p.param1);
        if constexpr (sizeof(T) == sizeof(float))
            output[oc * p.out_step + pos] = value;
        else
            output[oc * p.out_step + pos] = pack16(value, BF16);
    }
}

#if NCNN_INT8
struct DepthwiseInt8Params
{
    int inw, inh, outw, outh, outch;
    int inch_per_group, outch_per_group;
    int kw, kh, sw, sh, dw, dh, left, top;
    size_t in_cstep, out_cstep;
    int pad, activation;
    float param0, param1, input_scale, output_scale;
    bool input_float, requantize;
};

static __device__ __forceinline__ signed char depthwise_quantize(float value)
{
    return (signed char)fminf(127.f, fmaxf(-127.f, roundf(value)));
}

static __device__ __forceinline__ int depthwise_int8_input(const void* input, size_t plane, int x, int y, const DepthwiseInt8Params& p)
{
    if ((unsigned)x >= (unsigned)p.inw || (unsigned)y >= (unsigned)p.inh)
        return p.pad;

    const size_t i = plane + (size_t)y * p.inw + x;
    if (p.input_float)
        return depthwise_quantize(((const float*)input)[i] * p.input_scale);
    return ((const signed char*)input)[i];
}

// Widen each sample once for two adjacent output rows. Preserve the CPU
// path's integer padding, INT32 accumulation and separate dequantization.
template<int K>
static __global__ void convolutiondepthwise_rows_int8_kernel(const float* input, void* output, const signed char* weights,
                                                            const float* bias, const float* descales, DepthwiseInt8Params p)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    if (x >= p.outw || y >= p.outh)
        return;

    const int q = blockIdx.z;
    const float* plane = input + q * p.in_cstep;
    const signed char* filter = weights + q * K * K;
    int sums[2] = {};
#pragma unroll
    for (int r = 0; r < K + 1; r++)
    {
        const int iy = y - p.top + r;
#pragma unroll
        for (int k = 0; k < K; k++)
        {
            const int ix = x - p.left + k;
            const int value = (unsigned)iy < (unsigned)p.inh && (unsigned)ix < (unsigned)p.inw
                                  ? depthwise_quantize(plane[(size_t)iy * p.inw + ix] * p.input_scale) : p.pad;
            if (r < K)
                sums[0] += value * (int)filter[r * K + k];
            if (r > 0)
                sums[1] += value * (int)filter[(r - 1) * K + k];
        }
    }

#pragma unroll
    for (int i = 0; i < 2; i++)
    {
        if (y + i >= p.outh)
            continue;
        float value = __fmul_rn((float)sums[i], descales[q]);
        if (bias)
            value += bias[q];
        value = convolutiondepthwise_activation(value, p.activation, p.param0, p.param1);
        const size_t dst = q * p.out_cstep + (size_t)(y + i) * p.outw + x;
        if (p.requantize)
            ((signed char*)output)[dst] = depthwise_quantize(value * p.output_scale);
        else
            ((float*)output)[dst] = value;
    }
}

template<bool Depthwise3x3>
static __global__ void convolutiondepthwise_int8_kernel(const void* input, void* output, const signed char* weights,
                                                        const float* bias, const float* descales, DepthwiseInt8Params p)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)p.outw * p.outh)
        return;

    const int y = (int)(i / p.outw) * p.sh - p.top;
    const int x = (int)(i % p.outw) * p.sw - p.left;
    for (int oc = blockIdx.y; oc < p.outch; oc += gridDim.y)
    {
        const int g = Depthwise3x3 ? oc : oc / p.outch_per_group;
        const int channels = Depthwise3x3 ? 1 : p.inch_per_group;
        const int kh = Depthwise3x3 ? 3 : p.kh;
        const int kw = Depthwise3x3 ? 3 : p.kw;
        const signed char* kernel = weights + (size_t)oc * channels * kh * kw;
        int sum = 0;
        for (int q = 0; q < channels; q++)
        {
            const size_t plane = (size_t)(g * channels + q) * p.in_cstep;
            for (int ky = 0; ky < kh; ky++)
            {
                const int iy = y + ky * (Depthwise3x3 ? 1 : p.dh);
#if __CUDA_ARCH__ >= 610
                if (Depthwise3x3)
                {
                    // One signed 3-byte dot product per kernel row. The fourth lane is zero.
                    int values = 0;
                    int coeffs = 0;
#pragma unroll
                    for (int kx = 0; kx < 3; kx++)
                    {
                        values |= (unsigned char)depthwise_int8_input(input, plane, x + kx, iy, p) << (8 * kx);
                        coeffs |= (unsigned char)kernel[kx] << (8 * kx);
                    }
                    sum = __dp4a(values, coeffs, sum);
                }
                else
#endif
                {
                    for (int kx = 0; kx < kw; kx++)
                        sum += depthwise_int8_input(input, plane, x + kx * p.dw, iy, p) * kernel[kx];
                }
                kernel += kw;
            }
        }

        float value = __fmul_rn((float)sum, descales[g]);
        if (bias)
            value += bias[oc];
        value = convolutiondepthwise_activation(value, p.activation, p.param0, p.param1);
        const size_t dst = (size_t)oc * p.out_cstep + i;
        if (p.requantize)
            ((signed char*)output)[dst] = depthwise_quantize(value * p.output_scale);
        else
            ((float*)output)[dst] = value;
    }
}
#endif // NCNN_INT8

template<int ITEMS>
__global__ void convolutiondepthwise_depthwise_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    size_t in_cstep,
    size_t out_cstep,
    size_t weight_stride,
    int inw,
    int inh,
    int outw,
    int outh,
    int channels,
    int kernel_w,
    int kernel_h,
    int stride_w,
    int stride_h,
    int dilation_w,
    int dilation_h,
    int pad_left,
    int pad_top,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int tiles_per_row = (outw + ITEMS - 1) / ITEMS;
    const int tiles_per_channel = outh * tiles_per_row;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= channels * tiles_per_channel)
        return;

    const int q = index / tiles_per_channel;
    const int tile = index - q * tiles_per_channel;
    const int oy = tile / tiles_per_row;
    const int ox0 = (tile - oy * tiles_per_row) * ITEMS;

    float sum[ITEMS];
    const float initial = bias_term ? bias[q] : 0.f;
#pragma unroll
    for (int t = 0; t < ITEMS; t++)
        sum[t] = initial;

    const float* kptr = weight + (size_t)q * weight_stride;
    const float* inptr = input + (size_t)q * in_cstep;

    if (stride_w == 1 && dilation_w == 1 && kernel_w + ITEMS - 1 <= 16)
    {
        for (int ky = 0; ky < kernel_h; ky++)
        {
            const int iy = oy * stride_h + ky * dilation_h - pad_top;

            float values[16];
#pragma unroll
            for (int x = 0; x < 16; x++)
            {
                if (x < kernel_w + ITEMS - 1)
                {
                    const int ix = ox0 + x - pad_left;
                    values[x] = (unsigned)iy < (unsigned)inh && (unsigned)ix < (unsigned)inw ? inptr[(size_t)iy * inw + ix] : pad_value;
                }
                else
                {
                    values[x] = pad_value;
                }
            }

            for (int kx = 0; kx < kernel_w; kx++)
            {
                const float w = kptr[ky * kernel_w + kx];
#pragma unroll
                for (int t = 0; t < ITEMS; t++)
                    sum[t] += values[kx + t] * w;
            }
        }
    }
    else
    {
        for (int ky = 0; ky < kernel_h; ky++)
        {
            const int iy = oy * stride_h + ky * dilation_h - pad_top;
            for (int kx = 0; kx < kernel_w; kx++)
            {
                const float w = kptr[ky * kernel_w + kx];

#pragma unroll
                for (int t = 0; t < ITEMS; t++)
                {
                    const int ox = ox0 + t;
                    if (ox < outw)
                    {
                        const int ix = ox * stride_w + kx * dilation_w - pad_left;
                        const float v = (unsigned)iy < (unsigned)inh && (unsigned)ix < (unsigned)inw ? inptr[(size_t)iy * inw + ix] : pad_value;
                        sum[t] += v * w;
                    }
                }
            }
        }
    }

    float* outptr = output + (size_t)q * out_cstep + oy * outw + ox0;
#pragma unroll
    for (int t = 0; t < ITEMS; t++)
    {
        if (ox0 + t < outw)
            outptr[t] = convolutiondepthwise_activation(sum[t], activation_type, act_param0, act_param1);
    }
}

static __device__ __forceinline__ float convolutiondepthwise_load_guarded(const float* row, int x, int w, float pad_value)
{
    if (!row)
        return pad_value;

    return (unsigned)x < (unsigned)w ? row[x] : pad_value;
}

__global__ void convolutiondepthwise_depthwise_3x3s1_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    size_t in_cstep,
    size_t out_cstep,
    size_t weight_stride,
    int inw,
    int inh,
    int outw,
    int outh,
    int pad_left,
    int pad_top,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = (blockIdx.y * blockDim.y + threadIdx.y) * 2;
    const int q = blockIdx.z;
    if (ox >= outw || oy >= outh)
        return;

    const int ix = ox - pad_left;
    const int iy = oy - pad_top;
    const float* plane = input + (size_t)q * in_cstep;
    const float* k = weight + (size_t)q * weight_stride;
    float first = bias_term ? bias[q] : 0.f;
    float second = first;
    // Both outputs use the middle two input rows.
#pragma unroll
    for (int y = 0; y < 4; y++)
    {
        const int row = iy + y;
        const float* src = (unsigned)row < (unsigned)inh ? plane + (size_t)row * inw : 0;
#pragma unroll
        for (int x = 0; x < 3; x++)
        {
            const float value = convolutiondepthwise_load_guarded(src, ix + x, inw, pad_value);
            if (y < 3)
                first += value * k[y * 3 + x];
            if (y > 0)
                second += value * k[(y - 1) * 3 + x];
        }
    }
    float* dst = output + (size_t)q * out_cstep + oy * outw + ox;
    dst[0] = convolutiondepthwise_activation(first, activation_type, act_param0, act_param1);
    if (oy + 1 < outh)
        dst[outw] = convolutiondepthwise_activation(second, activation_type, act_param0, act_param1);
}

// Four adjacent input columns supply four stride-1 or two stride-2 outputs.
// NCNN channel padding and the dispatcher's row-width check align vector accesses.
template<int Stride>
static __global__ void convolutiondepthwise_depthwise3x3_columns_kernel(const float* in, float* out, const float* weights, const float* bias,
                                            size_t in_step, size_t out_step, size_t weight_step, int w, int h,
                                            int outh, int top, float padding, int activation, float p0, float p1)
{
    const int groups_per_row = w / 4;
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups_per_row * outh)
        return;
    const int q = blockIdx.y;
    const int y = group / groups_per_row;
    const int x = (group - y * groups_per_row) * 4;
    const int items = 4 / Stride;
    float sums[items];
    const float initial = bias ? bias[q] : 0.f;
#pragma unroll
    for (int i = 0; i < items; i++)
        sums[i] = initial;
    const float* k = weights + q * weight_step;
#pragma unroll
    for (int ky = 0; ky < 3; ky++)
    {
        const int iy = y * Stride - top + ky;
        float4 v = make_float4(padding, padding, padding, padding);
        float left = padding, right = padding;
        if ((unsigned)iy < (unsigned)h)
        {
            const float* row = in + q * in_step + (size_t)iy * w + x;
            v = *(const float4*)row;
            if (x) left = row[-1];
            if (Stride == 1 && x + 4 < w) right = row[4];
        }
        const float values[6] = {left, v.x, v.y, v.z, v.w, right};
#pragma unroll
        for (int i = 0; i < items; i++)
        {
#pragma unroll
            for (int kx = 0; kx < 3; kx++)
                sums[i] = fmaf(values[i * Stride + kx], k[ky * 3 + kx], sums[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < items; i++)
        sums[i] = convolutiondepthwise_activation(sums[i], activation, p0, p1);
    float* output = out + q * out_step + group * items;
    if (Stride == 1)
        *(float4*)output = make_float4(sums[0], sums[1], sums[2], sums[3]);
    else
        *(float2*)output = make_float2(sums[0], sums[1]);
}

__global__ void convolutiondepthwise_depthwise_3x3s2_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    size_t in_cstep,
    size_t out_cstep,
    size_t weight_stride,
    int inw,
    int inh,
    int outw,
    int outh,
    int pad_left,
    int pad_top,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int spatial = blockIdx.x * blockDim.x + threadIdx.x;
    if (spatial >= outw * outh)
        return;

    const int q = blockIdx.y;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;

    const float* inptr = input + (size_t)q * in_cstep;
    const float* kptr = weight + (size_t)q * weight_stride;
    float sum = bias_term ? bias[q] : 0.f;

    const int ix0 = ox * 2 - pad_left;
    const int iy0 = oy * 2 - pad_top;
    if (ix0 >= 0 && ix0 + 2 < inw && iy0 >= 0 && iy0 + 2 < inh)
    {
        const float* row0 = inptr + (size_t)iy0 * inw + ix0;
        const float* row1 = row0 + inw;
        const float* row2 = row1 + inw;
        sum += row0[0] * kptr[0] + row0[1] * kptr[1] + row0[2] * kptr[2];
        sum += row1[0] * kptr[3] + row1[1] * kptr[4] + row1[2] * kptr[5];
        sum += row2[0] * kptr[6] + row2[1] * kptr[7] + row2[2] * kptr[8];
    }
    else
    {
#pragma unroll
        for (int ky = 0; ky < 3; ky++)
        {
            const int iy = iy0 + ky;
            const float* row = (unsigned)iy < (unsigned)inh ? inptr + (size_t)iy * inw : 0;
#pragma unroll
            for (int kx = 0; kx < 3; kx++)
                sum += convolutiondepthwise_load_guarded(row, ix0 + kx, inw, pad_value) * kptr[ky * 3 + kx];
        }
    }

    output[(size_t)q * out_cstep + oy * outw + ox] = convolutiondepthwise_activation(sum, activation_type, act_param0, act_param1);
}

__global__ void convolutiondepthwise_depthwise_5x5_2d_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    size_t in_cstep,
    size_t out_cstep,
    size_t weight_stride,
    int inw,
    int inh,
    int outw,
    int outh,
    int pad_left,
    int pad_top,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int q = blockIdx.z;
    if (ox >= outw || oy >= outh)
        return;

    const float* inptr = input + (size_t)q * in_cstep;
    const float* kptr = weight + (size_t)q * weight_stride;
    float sum = bias_term ? bias[q] : 0.f;

    const int ix0 = ox - pad_left;
    const int iy0 = oy - pad_top;
    if (ix0 >= 0 && ix0 + 4 < inw && iy0 >= 0 && iy0 + 4 < inh)
    {
        const float* row0 = inptr + (size_t)iy0 * inw + ix0;
        const float* row1 = row0 + inw;
        const float* row2 = row1 + inw;
        const float* row3 = row2 + inw;
        const float* row4 = row3 + inw;
        sum += row0[0] * kptr[0] + row0[1] * kptr[1] + row0[2] * kptr[2] + row0[3] * kptr[3] + row0[4] * kptr[4];
        sum += row1[0] * kptr[5] + row1[1] * kptr[6] + row1[2] * kptr[7] + row1[3] * kptr[8] + row1[4] * kptr[9];
        sum += row2[0] * kptr[10] + row2[1] * kptr[11] + row2[2] * kptr[12] + row2[3] * kptr[13] + row2[4] * kptr[14];
        sum += row3[0] * kptr[15] + row3[1] * kptr[16] + row3[2] * kptr[17] + row3[3] * kptr[18] + row3[4] * kptr[19];
        sum += row4[0] * kptr[20] + row4[1] * kptr[21] + row4[2] * kptr[22] + row4[3] * kptr[23] + row4[4] * kptr[24];
    }
    else
    {
#pragma unroll
        for (int ky = 0; ky < 5; ky++)
        {
            const int iy = iy0 + ky;
            const float* row = (unsigned)iy < (unsigned)inh ? inptr + (size_t)iy * inw : 0;
#pragma unroll
            for (int kx = 0; kx < 5; kx++)
                sum += convolutiondepthwise_load_guarded(row, ix0 + kx, inw, pad_value) * kptr[ky * 5 + kx];
        }
    }

    output[(size_t)q * out_cstep + oy * outw + ox] = convolutiondepthwise_activation(sum, activation_type, act_param0, act_param1);
}

__global__ void convolutiondepthwise_group_kernel(
    const float* input,
    float* output,
    const float* weight,
    const float* bias,
    size_t in_cstep,
    size_t out_cstep,
    size_t weight_stride,
    int inw,
    int inh,
    int outw,
    int outh,
    int inch,
    int outch,
    int group,
    int kernel_w,
    int kernel_h,
    int stride_w,
    int stride_h,
    int dilation_w,
    int dilation_h,
    int pad_left,
    int pad_top,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int spatial_size = outw * outh;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= outch * spatial_size)
        return;

    const int oc = index / spatial_size;
    const int spatial = index - oc * spatial_size;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;

    const int inch_g = inch / group;
    const int outch_g = outch / group;
    const int g = oc / outch_g;

    float sum = bias_term ? bias[oc] : 0.f;
    const float* kptr = weight + (size_t)oc * weight_stride;

    for (int q = 0; q < inch_g; q++)
    {
        const float* inptr = input + (size_t)(g * inch_g + q) * in_cstep;
        for (int ky = 0; ky < kernel_h; ky++)
        {
            const int iy = oy * stride_h + ky * dilation_h - pad_top;
            for (int kx = 0; kx < kernel_w; kx++)
            {
                const int ix = ox * stride_w + kx * dilation_w - pad_left;
                const float v = (unsigned)iy < (unsigned)inh && (unsigned)ix < (unsigned)inw ? inptr[(size_t)iy * inw + ix] : pad_value;
                sum += v * kptr[ky * kernel_w + kx];
            }
        }
        kptr += kernel_w * kernel_h;
    }

    output[(size_t)oc * out_cstep + spatial] = convolutiondepthwise_activation(sum, activation_type, act_param0, act_param1);
}

static void convolutiondepthwise_compute_output_size(
    int inw,
    int inh,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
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

    effective_pad_left = 0;
    effective_pad_top = 0;

    if (pad_left == -233 && pad_right == -233 && pad_top == -233 && pad_bottom == -233)
    {
        outw = (inw + stride_w - 1) / stride_w;
        outh = (inh + stride_h - 1) / stride_h;
        const int wpad = kernel_extent_w + ((inw - 1) / stride_w) * stride_w - inw;
        const int hpad = kernel_extent_h + ((inh - 1) / stride_h) * stride_h - inh;
        effective_pad_left = wpad / 2;
        effective_pad_top = hpad / 2;
    }
    else if (pad_left == -234 && pad_right == -234 && pad_top == -234 && pad_bottom == -234)
    {
        outw = (inw + stride_w - 1) / stride_w;
        outh = (inh + stride_h - 1) / stride_h;
        const int wpad = kernel_extent_w + ((inw - 1) / stride_w) * stride_w - inw;
        const int hpad = kernel_extent_h + ((inh - 1) / stride_h) * stride_h - inh;
        effective_pad_left = wpad - wpad / 2;
        effective_pad_top = hpad - hpad / 2;
    }
    else if (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0)
    {
        outw = (inw + pad_left + pad_right - kernel_extent_w) / stride_w + 1;
        outh = (inh + pad_top + pad_bottom - kernel_extent_h) / stride_h + 1;
        effective_pad_left = pad_left;
        effective_pad_top = pad_top;
    }
    else
    {
        outw = (inw - kernel_extent_w) / stride_w + 1;
        outh = (inh - kernel_extent_h) / stride_h + 1;
    }
}

int convolutiondepthwise_cuda(const ConvolutionDepthWise& layer, const CudaMat& input_blob,
                          const CudaMat& weight_blob, const CudaMat& bias_blob, const CudaMat& descale_blob,
                          CudaMat& output_blob, bool weight_bf16, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    const int kernel_w = layer.dynamic_weight ? weight_blob.w : layer.kernel_w;
    const int kernel_h = layer.dynamic_weight ? weight_blob.h : layer.kernel_h;
    const int output_channels = layer.dynamic_weight ? weight_blob.c : layer.num_output;
    const int stride_w = layer.stride_w, stride_h = layer.stride_h;
    const int dilation_w = layer.dilation_w, dilation_h = layer.dilation_h;
    const int group = layer.group, bias_term = layer.bias_term, activation_type = layer.activation_type;
    const float pad_value = layer.pad_value;

    if (&output_blob == &input_blob || &output_blob == &weight_blob || &output_blob == &bias_blob)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  input and output must be distinct tensors");
        return -100;
    }
    if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  empty input, weights or bias");
        return -100;
    }
    const bool quantized = layer.int8_scale_term != 0;
    if (quantized && (!opt.use_int8_inference || descale_blob.empty()))
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  INT8 inference disabled or missing descales");
        return -1;
    }
    const bool low = !quantized && input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
    const bool narrow_weights = !quantized && weight_blob.elemsize == 2u && (!layer.dynamic_weight || opt.use_fp16_storage || opt.use_bf16_storage);
    const bool bf16 = narrow_weights ? weight_bf16 : opt.use_bf16_storage;
    if (((low || narrow_weights) && input_blob.dims > 3) || (!low && input_blob.elemsize != sizeof(float) && !(quantized && input_blob.elemsize == 1u))
        || (!narrow_weights && weight_blob.elemsize != (quantized ? 1u : sizeof(float)))
        || (bias_term && bias_blob.elemsize != sizeof(float) && !(low && bias_blob.elemsize == 2u)))
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid input, weight or bias precision");
        return -100;
    }

    const int inw = input_blob.w;
    const int inh = input_blob.h;
    const int inch = input_blob.c;
    if (group <= 0 || inch % group != 0 || output_channels % group != 0)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid channel grouping");
        return -100;
    }
    const size_t weights_per_output = (size_t)(inch / group) * kernel_w * kernel_h;
    if (layer.dynamic_weight)
    {
        if (weight_blob.dims != 4 || weight_blob.d != inch / group || (bias_term && (size_t)bias_blob.w * bias_blob.h * bias_blob.d * bias_blob.c < (size_t)output_channels))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid dynamic weight or bias shape");
            return -100;
        }
    }
    else if (weights_per_output * output_channels != (size_t)layer.weight_data_size)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  incorrect static weight count");
        return -100;
    }

    const size_t weight_stride = layer.dynamic_weight ? weight_blob.cstep : weights_per_output;

    int outw = 0;
    int outh = 0;
    int effective_pad_left = 0;
    int effective_pad_top = 0;
    convolutiondepthwise_compute_output_size(
        inw,
        inh,
        kernel_w,
        kernel_h,
        dilation_w,
        dilation_h,
        stride_w,
        stride_h,
        layer.pad_left,
        layer.pad_right,
        layer.pad_top,
        layer.pad_bottom,
        outw,
        outh,
        effective_pad_left,
        effective_pad_top);

    if (outw <= 0 || outh <= 0)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid output shape");
        return -100;
    }

    const size_t output_elemsize = layer.int8_scale_term > 100 ? 1u : low ? 2u : sizeof(float);
    const bool reuse_top_blob = !output_blob.empty()
                                && output_blob.gpu_data != input_blob.gpu_data
                                && output_blob.gpu_data != weight_blob.gpu_data
                                && output_blob.gpu_data != bias_blob.gpu_data
                                && output_blob.allocator == opt.blob_cudaallocator
                                && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1
                                && output_blob.dims == 3
                                && output_blob.elemsize == output_elemsize
                                && output_blob.w == outw
                                && output_blob.h == outh
                                && output_blob.c == output_channels;
    if (!reuse_top_blob)
    {
        CudaMat output;
        output.create(outw, outh, output_channels, output_elemsize, opt.blob_cudaallocator);
        if (output.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  output allocation failed");
            return -100;
        }

        output_blob = output;
    }

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = layer.activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = layer.activation_params[1];

    const float* input_ptr = static_cast<const float*>(input_blob.gpu_data);
    float* output_ptr = static_cast<float*>(output_blob.gpu_data);
    const float* weight_ptr = static_cast<const float*>(weight_blob.gpu_data);
    const float* bias_ptr = bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0;

    const int threads = 256;
    const bool depthwise = inch == group && output_channels == group;

    // Keep complete groups in each tile and preserve mixed-storage and half-product paths.
    const bool group3x3 = !depthwise && !quantized && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1
                          && stride_w == stride_h && (stride_w == 1 || stride_w == 2)
                          && (inch / group) % 4 == 0 && (output_channels / group) % 4 == 0
                          && outw >= 8 && outh >= 4 && outh <= 4 * 65535 && output_channels <= 4 * 65535
                          && low == narrow_weights && (!low || bf16 || !opt.use_fp16_arithmetic)
                          && (!bias_term || (bias_blob.elemsize == sizeof(float) && bias_blob.c == 1));

    const bool rows16 = depthwise && low && narrow_weights && (bf16 || !opt.use_fp16_arithmetic)
                        && (!bias_term || (bias_blob.elemsize == sizeof(float) && bias_blob.c == 1))
                        && dilation_w == 1 && dilation_h == 1 && stride_w == stride_h
                        && (stride_w == 1 || stride_w == 2) && output_channels <= 65535 && outh <= 8 * 65535
                        && ((kernel_w == 3 && kernel_h == 3) || (kernel_w == 5 && kernel_h == 5 && stride_w == 1));

#if NCNN_INT8
    if (quantized)
    {
        const bool requantize = layer.int8_scale_term > 100;
        const DepthwiseInt8Params p = {
            inw, inh, outw, outh, output_channels, inch / group, output_channels / group,
            kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, effective_pad_left, effective_pad_top,
            input_blob.cstep, output_blob.cstep, (signed char)pad_value, activation_type, act_param0, act_param1,
            layer.bottom_blob_int8_scales[0], requantize ? layer.top_blob_int8_scales[0] : 1.f,
            input_blob.elemsize == sizeof(float), requantize
        };
        const size_t spatial = (size_t)outw * outh;
        // Keep the final block of each small channel plane occupied.
        const int block = depthwise && spatial <= 256 ? 64 : 128;
        const dim3 grid((unsigned int)((spatial + block - 1) / block), output_channels < 65535 ? output_channels : 65535);
        const signed char* weights = static_cast<const signed char*>(weight_blob.gpu_data);
        const float* descales = static_cast<const float*>(descale_blob.gpu_data);
        // Row reuse pays off on unit-stride maps with at least a full 8x8
        // tile. Keep small planes and strided windows on the linear kernel.
        if (depthwise && p.input_float && !opt.use_int8_arithmetic && kernel_w == kernel_h
            && (kernel_w == 3 || kernel_w == 5) && dilation_w == 1 && dilation_h == 1
            && stride_w == 1 && stride_h == 1 && outw >= 8 && outh >= 8
            && output_channels <= 65535 && outh <= 8 * 65535)
        {
            const unsigned int columns = outw <= 8 ? 8 : outw <= 16 ? 16 : 32;
            const dim3 threads_per_block(columns, 4);
            const dim3 blocks_per_grid((outw - 1) / columns + 1, (outh - 1) / 8 + 1, output_channels);
            auto kernel = kernel_w == 5 ? convolutiondepthwise_rows_int8_kernel<5> : convolutiondepthwise_rows_int8_kernel<3>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input_ptr, output_blob.gpu_data, weights, bias_ptr, descales, p);
        }
        else if (opt.use_int8_storage && opt.use_int8_arithmetic && depthwise && kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1)
            convolutiondepthwise_int8_kernel<true><<<grid, block, 0, stream>>>(input_blob.gpu_data, output_blob.gpu_data, weights, bias_ptr, descales, p);
        else
            convolutiondepthwise_int8_kernel<false><<<grid, block, 0, stream>>>(input_blob.gpu_data, output_blob.gpu_data, weights, bias_ptr, descales, p);
    }
    else
#endif // NCNN_INT8
    if (low || narrow_weights || group3x3)
    {
        const DepthwiseFloatParams p = {
            inw, inh, outw, outh, inch / group, output_channels / group, kernel_w, kernel_h,
            stride_w, stride_h, dilation_w, dilation_h, effective_pad_left, effective_pad_top,
            input_blob.cstep, output_blob.cstep, weight_stride, bias_blob.cstep,
            bias_term ? bias_blob.w * bias_blob.h * bias_blob.d : 1, activation_type,
            pad_value, act_param0, act_param1, weight_blob.elemsize == 4u, bias_blob.elemsize == 4u
        };
        const unsigned short* in = (const unsigned short*)input_blob.gpu_data;
        unsigned short* out = (unsigned short*)output_blob.gpu_data;
        if (group3x3)
        {
            if (!low)
                launch_group3x3<false>(input_ptr, weight_ptr, bias_ptr, output_ptr, output_channels, p, stream);
            else if (bf16)
                launch_group3x3<true>(in, (const unsigned short*)weight_blob.gpu_data, bias_ptr, out, output_channels, p, stream);
            else
                launch_group3x3<false>(in, (const unsigned short*)weight_blob.gpu_data, bias_ptr, out, output_channels, p, stream);
        }
        else if (rows16)
        {
            const unsigned short* filters = (const unsigned short*)weight_blob.gpu_data;
            const unsigned int columns = outw <= 8 ? 8 : outw <= 16 ? 16 : 32;
            const dim3 threads_per_block(columns, 4);
            const dim3 blocks_per_grid((outw - 1) / columns + 1, (outh - 1) / 8 + 1, output_channels);
            if (bf16)
            {
                if (kernel_w == 5)
                    convolutiondepthwise_rows16_kernel<5, 1, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, filters, bias_ptr, out, p);
                else if (stride_w == 2)
                    convolutiondepthwise_rows16_kernel<3, 2, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, filters, bias_ptr, out, p);
                else
                    convolutiondepthwise_rows16_kernel<3, 1, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, filters, bias_ptr, out, p);
            }
            else if (kernel_w == 5)
                convolutiondepthwise_rows16_kernel<5, 1, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, filters, bias_ptr, out, p);
            else if (stride_w == 2)
                convolutiondepthwise_rows16_kernel<3, 2, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, filters, bias_ptr, out, p);
            else
                convolutiondepthwise_rows16_kernel<3, 1, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, filters, bias_ptr, out, p);
        }
        else
        {
            const int threads_per_block = 128;
            const dim3 blocks_per_grid((unsigned int)(((size_t)outw * outh - 1) / threads_per_block + 1), output_channels < 65535 ? output_channels : 65535);
            if (!low)
            {
                // FP32 activations keep their storage and FP32 arithmetic even
                // when the pipeline owns a 16-bit filter.
                if (bf16)
                    convolutiondepthwise_depthwise16_kernel<true, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input_ptr, weight_blob.gpu_data, bias_blob.gpu_data, output_ptr, output_channels, p);
                else
                    convolutiondepthwise_depthwise16_kernel<false, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input_ptr, weight_blob.gpu_data, bias_blob.gpu_data, output_ptr, output_channels, p);
            }
            else if (bf16)
                convolutiondepthwise_depthwise16_kernel<true, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, weight_blob.gpu_data, bias_blob.gpu_data, out, output_channels, p);
            else if (opt.use_fp16_arithmetic)
                convolutiondepthwise_depthwise16_kernel<false, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, weight_blob.gpu_data, bias_blob.gpu_data, out, output_channels, p);
            else
                convolutiondepthwise_depthwise16_kernel<false, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(in, weight_blob.gpu_data, bias_blob.gpu_data, out, output_channels, p);
        }
    }
    else if (depthwise)
    {
        const int tiles_per_row = (outw + 3) / 4;
        const int total = output_channels * outh * tiles_per_row;
        const int blocks = (total + threads - 1) / threads;
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1
            && stride_w == stride_h && (stride_w == 1 || stride_w == 2) && output_channels <= 65535 && (stride_w == 2 || outh <= 8 * 65535))
        {
            if (inw % 4 == 0 && inw >= 32 && inw <= 64 && effective_pad_left == 1 && outw == inw / stride_w)
            {
                const dim3 grid(((inw / 4) * outh - 1) / 64 + 1, output_channels);
                if (stride_w == 1)
                    convolutiondepthwise_depthwise3x3_columns_kernel<1><<<grid, 64, 0, stream>>>(input_ptr, output_ptr, weight_ptr, bias_ptr,
                        input_blob.cstep, output_blob.cstep, weight_stride, inw, inh, outh, effective_pad_top,
                        pad_value, activation_type, act_param0, act_param1);
                else
                    convolutiondepthwise_depthwise3x3_columns_kernel<2><<<grid, 64, 0, stream>>>(input_ptr, output_ptr, weight_ptr, bias_ptr,
                        input_blob.cstep, output_blob.cstep, weight_stride, inw, inh, outh, effective_pad_top,
                        pad_value, activation_type, act_param0, act_param1);
            }
            else if (stride_w == 1)
            {
                const unsigned int tile_w = outw <= 16 ? 16 : 32;
                const dim3 block(tile_w, 128 / tile_w);
                const dim3 grid((outw - 1) / block.x + 1, (outh - 1) / (2 * block.y) + 1, output_channels);
                convolutiondepthwise_depthwise_3x3s1_kernel<<<grid, block, 0, stream>>>(
                    input_ptr, output_ptr, weight_ptr, bias_ptr, input_blob.cstep, output_blob.cstep, weight_stride,
                    inw, inh, outw, outh, effective_pad_left, effective_pad_top, pad_value, bias_term, activation_type, act_param0, act_param1);
            }
            else
            {
                const int block = 128;
                const dim3 grid((outw * outh - 1) / block + 1, output_channels);
                convolutiondepthwise_depthwise_3x3s2_kernel<<<grid, block, 0, stream>>>(
                    input_ptr, output_ptr, weight_ptr, bias_ptr, input_blob.cstep, output_blob.cstep, weight_stride,
                    inw, inh, outw, outh, effective_pad_left, effective_pad_top, pad_value, bias_term, activation_type, act_param0, act_param1);
            }
        }
        else if (kernel_w == 5 && kernel_h == 5 && stride_w == 1 && stride_h == 1 && dilation_w == 1 && dilation_h == 1 && outw >= 32 && outh <= 8 * 65535 && output_channels <= 65535)
        {
            const dim3 block(32, 8);
            const dim3 grid((outw + block.x - 1) / block.x, (outh + block.y - 1) / block.y, output_channels);
            convolutiondepthwise_depthwise_5x5_2d_kernel<<<grid, block, 0, stream>>>(
                input_ptr,
                output_ptr,
                weight_ptr,
                bias_ptr,
                input_blob.cstep,
                output_blob.cstep,
                weight_stride,
                inw,
                inh,
                outw,
                outh,
                effective_pad_left,
                effective_pad_top,
                pad_value,
                bias_term,
                activation_type,
                act_param0,
                act_param1);
        }
        else
        {
            convolutiondepthwise_depthwise_kernel<4><<<blocks, threads, 0, stream>>>(
                input_ptr,
                output_ptr,
                weight_ptr,
                bias_ptr,
                input_blob.cstep,
                output_blob.cstep,
                weight_stride,
                inw,
                inh,
                outw,
                outh,
                output_channels,
                kernel_w,
                kernel_h,
                stride_w,
                stride_h,
                dilation_w,
                dilation_h,
                effective_pad_left,
                effective_pad_top,
                pad_value,
                bias_term,
                activation_type,
                act_param0,
                act_param1);
        }
    }
    else
    {
        const int total = output_channels * outw * outh;
        const int blocks = (total + threads - 1) / threads;
        convolutiondepthwise_group_kernel<<<blocks, threads, 0, stream>>>(
            input_ptr,
            output_ptr,
            weight_ptr,
            bias_ptr,
            input_blob.cstep,
            output_blob.cstep,
            weight_stride,
            inw,
            inh,
            outw,
            outh,
            inch,
            output_channels,
            group,
            kernel_w,
            kernel_h,
            stride_w,
            stride_h,
            dilation_w,
            dilation_h,
            effective_pad_left,
            effective_pad_top,
            pad_value,
            bias_term,
            activation_type,
            act_param0,
            act_param1);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
