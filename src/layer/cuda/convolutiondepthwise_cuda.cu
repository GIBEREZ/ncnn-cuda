// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise_cuda.h"
#if NCNN_CUDA

#include <cuda_runtime.h>

#ifndef NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG
#define NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG 0
#endif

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

int convolutiondepthwise_cuda(const ConvolutionDepthWise& layer, const CudaMat& bottom_blob,
                          const CudaMat& weight_blob, const CudaMat& bias_blob, CudaMat& top_blob, const Option& opt)
{
    const int kernel_w = layer.dynamic_weight ? weight_blob.w : layer.kernel_w;
    const int kernel_h = layer.dynamic_weight ? weight_blob.h : layer.kernel_h;
    const int output_channels = layer.dynamic_weight ? weight_blob.c : layer.num_output;
    const int stride_w = layer.stride_w, stride_h = layer.stride_h;
    const int dilation_w = layer.dilation_w, dilation_h = layer.dilation_h;
    const int group = layer.group, bias_term = layer.bias_term, activation_type = layer.activation_type;
    const float pad_value = layer.pad_value;
#if NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG
    NCNN_LOGE("  *  Running CUDA ConvolutionDepthWise forward  kernel=%dx%d stride=%dx%d dilation=%dx%d group=%d bias=%d activation=%d dynamic=%d",
              kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, group, bias_term, activation_type, layer.dynamic_weight);
#endif

    if (&top_blob == &bottom_blob || &top_blob == &weight_blob || &top_blob == &bias_blob)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  input and output must be distinct tensors");
        return -100;
    }
    if (bottom_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  empty input, weights or bias");
        return -100;
    }
    if (bottom_blob.elemsize != sizeof(float) || weight_blob.elemsize != sizeof(float) || (bias_term && bias_blob.elemsize != sizeof(float)))
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  expected FP32 tensors");
        return -100;
    }

    const int inw = bottom_blob.w;
    const int inh = bottom_blob.h;
    const int inch = bottom_blob.c;
    if (group <= 0 || inch % group != 0 || output_channels % group != 0)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid channel grouping");
        return -100;
    }
    const size_t weights_per_output = (size_t)(inch / group) * kernel_w * kernel_h;
    if (layer.dynamic_weight)
    {
        if (weight_blob.dims != 4 || weight_blob.d != inch / group || (bias_term && bias_blob.total() < output_channels))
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

    const bool reuse_top_blob = !top_blob.empty()
                                && top_blob.gpu_data != bottom_blob.gpu_data
                                && top_blob.gpu_data != weight_blob.gpu_data
                                && top_blob.gpu_data != bias_blob.gpu_data
                                && top_blob.dims == 3
                                && top_blob.elemsize == sizeof(float)
                                && top_blob.w == outw
                                && top_blob.h == outh
                                && top_blob.c == output_channels;
    if (!reuse_top_blob)
    {
        CudaMat output;
        output.create(outw, outh, output_channels, sizeof(float), opt.blob_cudaallocator);
        if (output.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  output allocation failed");
            return -100;
        }

        top_blob = output;
    }

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = layer.activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = layer.activation_params[1];

    const float* input_ptr = static_cast<const float*>(bottom_blob.gpu_data);
    float* output_ptr = static_cast<float*>(top_blob.gpu_data);
    const float* weight_ptr = static_cast<const float*>(weight_blob.gpu_data);
    const float* bias_ptr = bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0;

    const int threads = 256;
    const bool depthwise = inch == group && output_channels == group;

    if (depthwise)
    {
        const int tiles_per_row = (outw + 3) / 4;
        const int total = output_channels * outh * tiles_per_row;
        const int blocks = (total + threads - 1) / threads;
        if (kernel_w == 3 && kernel_h == 3 && dilation_w == 1 && dilation_h == 1
            && stride_w == stride_h && (stride_w == 1 || stride_w == 2) && output_channels <= 65535 && (stride_w == 2 || outh <= 8 * 65535))
        {
            if (stride_w == 1)
            {
                const unsigned int tile_w = outw <= 16 ? 16 : 32;
                const dim3 block(tile_w, 128 / tile_w);
                const dim3 grid((outw - 1) / block.x + 1, (outh - 1) / (2 * block.y) + 1, output_channels);
                convolutiondepthwise_depthwise_3x3s1_kernel<<<grid, block>>>(
                    input_ptr, output_ptr, weight_ptr, bias_ptr, bottom_blob.cstep, top_blob.cstep, weight_stride,
                    inw, inh, outw, outh, effective_pad_left, effective_pad_top, pad_value, bias_term, activation_type, act_param0, act_param1);
            }
            else
            {
                const int block = 128;
                const dim3 grid((outw * outh - 1) / block + 1, output_channels);
                convolutiondepthwise_depthwise_3x3s2_kernel<<<grid, block>>>(
                    input_ptr, output_ptr, weight_ptr, bias_ptr, bottom_blob.cstep, top_blob.cstep, weight_stride,
                    inw, inh, outw, outh, effective_pad_left, effective_pad_top, pad_value, bias_term, activation_type, act_param0, act_param1);
            }
        }
        else if (kernel_w == 5 && kernel_h == 5 && stride_w == 1 && stride_h == 1 && dilation_w == 1 && dilation_h == 1 && outw >= 32 && outh <= 8 * 65535 && output_channels <= 65535)
        {
            const dim3 block(32, 8);
            const dim3 grid((outw + block.x - 1) / block.x, (outh + block.y - 1) / block.y, output_channels);
            convolutiondepthwise_depthwise_5x5_2d_kernel<<<grid, block>>>(
                input_ptr,
                output_ptr,
                weight_ptr,
                bias_ptr,
                bottom_blob.cstep,
                top_blob.cstep,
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
            convolutiondepthwise_depthwise_kernel<4><<<blocks, threads>>>(
                input_ptr,
                output_ptr,
                weight_ptr,
                bias_ptr,
                bottom_blob.cstep,
                top_blob.cstep,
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
        convolutiondepthwise_group_kernel<<<blocks, threads>>>(
            input_ptr,
            output_ptr,
            weight_ptr,
            bias_ptr,
            bottom_blob.cstep,
            top_blob.cstep,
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
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  %s", cudaGetErrorString(err));
        return -1;
    }

#if NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG
    NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
    NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward done");
#endif
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
