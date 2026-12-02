// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_cuda.h"

#include <cuda_runtime.h>
#include <float.h>

namespace ncnn {

static bool pooling_output_matches(const CudaMat& blob, int dims, int w, int h, int c, size_t elemsize)
{
    return !blob.empty() && blob.dims == dims && blob.w == w && blob.h == h && blob.c == c
           && blob.elemsize == elemsize;
}

template<bool MAX_POOL>
__global__ void pooling_global_kernel(const float* input, float* output, int size, int cstep)
{
    __shared__ float scratch[64];

    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    const float* ptr = input + q * cstep;

    float value = MAX_POOL ? -FLT_MAX : 0.f;
    for (int i = tid; i < size; i += blockDim.x)
    {
        const float v = ptr[i];
        if (MAX_POOL)
            value = fmaxf(value, v);
        else
            value += v;
    }

    scratch[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            if (MAX_POOL)
                scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
            else
                scratch[tid] += scratch[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0)
        output[q] = MAX_POOL ? scratch[0] : scratch[0] / size;
}

template<int KW, int KH, int POOL_METHOD, int INCLUDE_PAD>
__global__ void pooling_window_kernel(const float* input, float* output,
                                      int w, int h, int cstep,
                                      int outw, int outh, size_t out_cstep,
                                      int kernel_w, int kernel_h, int stride_w, int stride_h,
                                      int input_pad_left, int input_pad_top,
                                      int pad_left, int pad_right, int pad_top, int pad_bottom,
                                      int border_w, int border_h, int wtailpad, int htailpad)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int q = blockIdx.z;
    if (ox >= outw || oy >= outh)
        return;

    const int kw_count = KW > 0 ? KW : kernel_w;
    const int kh_count = KH > 0 ? KH : kernel_h;
    const int sy0 = oy * stride_h;
    const int sx0 = ox * stride_w;
    const float* channel = input + q * cstep;

    if (POOL_METHOD == 0)
    {
        float value = -FLT_MAX;
        #pragma unroll
        for (int ky = 0; ky < kh_count; ky++)
        {
            const int sy = sy0 + ky;
            const int iy = sy - input_pad_top;
            if (iy < 0 || iy >= h)
                continue;
            #pragma unroll
            for (int kx = 0; kx < kw_count; kx++)
            {
                const int sx = sx0 + kx;
                const int ix = sx - input_pad_left;
                if (ix < 0 || ix >= w)
                    continue;
                value = fmaxf(value, __ldg(channel + iy * w + ix));
            }
        }
        output[q * out_cstep + oy * outw + ox] = value;
        return;
    }

    if (INCLUDE_PAD)
    {
        float sum = 0.f;
        #pragma unroll
        for (int ky = 0; ky < kh_count; ky++)
        {
            const int sy = sy0 + ky;
            const int iy = sy - input_pad_top;
            const bool y_inside = iy >= 0 && iy < h;
            #pragma unroll
            for (int kx = 0; kx < kw_count; kx++)
            {
                const int sx = sx0 + kx;
                const int ix = sx - input_pad_left;
                if (y_inside && ix >= 0 && ix < w)
                    sum += __ldg(channel + iy * w + ix);
            }
        }
        output[q * out_cstep + oy * outw + ox] = sum / (kernel_w * kernel_h);
        return;
    }

    float sum = 0.f;
    int area = 0;
    #pragma unroll
    for (int ky = 0; ky < kh_count; ky++)
    {
        const int sy = sy0 + ky;
        if (sy < pad_top)
            continue;
        if (sy >= border_h - pad_bottom - htailpad)
            break;

        const int iy = sy - input_pad_top;
        const bool y_inside = iy >= 0 && iy < h;
        #pragma unroll
        for (int kx = 0; kx < kw_count; kx++)
        {
            const int sx = sx0 + kx;
            if (sx < pad_left)
                continue;
            if (sx >= border_w - pad_right - wtailpad)
                break;

            const int ix = sx - input_pad_left;
            if (y_inside && ix >= 0 && ix < w)
                sum += __ldg(channel + iy * w + ix);
            area++;
        }
    }

    output[q * out_cstep + oy * outw + ox] = sum / area;
}

template<bool MAX_POOL>
__global__ void pooling_adaptive_kernel(const float* input, float* output,
                                        int w, int h, int cstep,
                                        int outw, int outh, size_t out_cstep)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int q = blockIdx.z;
    if (ox >= outw || oy >= outh)
        return;

    const int iw0 = w * ox / outw;
    const int iw1 = (w * (ox + 1) + outw - 1) / outw;
    const int ih0 = h * oy / outh;
    const int ih1 = (h * (oy + 1) + outh - 1) / outh;
    const int wk = iw1 - iw0;
    const int hk = ih1 - ih0;
    const float* channel = input + q * cstep;

    float value = MAX_POOL ? -FLT_MAX : 0.f;
    for (int iy = ih0; iy < ih1; iy++)
    {
        for (int ix = iw0; ix < iw1; ix++)
        {
            const float v = __ldg(channel + iy * w + ix);
            if (MAX_POOL)
                value = fmaxf(value, v);
            else
                value += v;
        }
    }

    if (!MAX_POOL)
        value = value / hk / wk;
    output[q * out_cstep + oy * outw + ox] = value;
}

template<int KW, int KH>
static int launch_pooling_window(const CudaMat& bottom_blob, CudaMat& top_blob,
                                 int pooling_type, int include_pad,
                                 int kernel_w, int kernel_h, int stride_w, int stride_h,
                                 int input_pad_left, int input_pad_top,
                                 int pad_left, int pad_right, int pad_top, int pad_bottom,
                                 int outw, int outh, int border_w, int border_h,
                                 int wtailpad, int htailpad)
{
    const dim3 block(16, 16);
    const dim3 grid((outw + block.x - 1) / block.x, (outh + block.y - 1) / block.y, bottom_blob.c);

    const float* input = static_cast<const float*>(bottom_blob.gpu_data);
    float* output = static_cast<float*>(top_blob.gpu_data);

    if (pooling_type == 0)
    {
        pooling_window_kernel<KW, KH, 0, 0><<<grid, block>>>(
            input, output, bottom_blob.w, bottom_blob.h, (int)bottom_blob.cstep,
            outw, outh, top_blob.cstep,
            kernel_w, kernel_h, stride_w, stride_h,
            input_pad_left, input_pad_top,
            pad_left, pad_right, pad_top, pad_bottom,
            border_w, border_h, wtailpad, htailpad);
    }
    else if (include_pad)
    {
        pooling_window_kernel<KW, KH, 1, 1><<<grid, block>>>(
            input, output, bottom_blob.w, bottom_blob.h, (int)bottom_blob.cstep,
            outw, outh, top_blob.cstep,
            kernel_w, kernel_h, stride_w, stride_h,
            input_pad_left, input_pad_top,
            pad_left, pad_right, pad_top, pad_bottom,
            border_w, border_h, wtailpad, htailpad);
    }
    else
    {
        pooling_window_kernel<KW, KH, 1, 0><<<grid, block>>>(
            input, output, bottom_blob.w, bottom_blob.h, (int)bottom_blob.cstep,
            outw, outh, top_blob.cstep,
            kernel_w, kernel_h, stride_w, stride_h,
            input_pad_left, input_pad_top,
            pad_left, pad_right, pad_top, pad_bottom,
            border_w, border_h, wtailpad, htailpad);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int Pooling_cuda::forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob) const
{
    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int channels = bottom_blob.c;
    const size_t elemsize = bottom_blob.elemsize;

    if (global_pooling)
    {
        if (!pooling_output_matches(top_blob, 1, channels, 1, 1, elemsize))
        {
            top_blob.create(channels, elemsize);
            if (top_blob.empty())
                return -100;
        }

        const int size = w * h;
        if (size == 0)
            return 0;

        const int threads = 64;
        if (pooling_type == PoolMethod_MAX)
        {
            pooling_global_kernel<true><<<channels, threads>>>(
                static_cast<const float*>(bottom_blob.gpu_data),
                static_cast<float*>(top_blob.gpu_data),
                size, (int)bottom_blob.cstep);
        }
        else
        {
            pooling_global_kernel<false><<<channels, threads>>>(
                static_cast<const float*>(bottom_blob.gpu_data),
                static_cast<float*>(top_blob.gpu_data),
                size, (int)bottom_blob.cstep);
        }

        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    if (adaptive_pooling)
    {
        const int outw = out_w == -233 ? w : out_w;
        const int outh = out_h == -233 ? h : out_h;

        if (outw == w && outh == h)
        {
            top_blob = bottom_blob;
            return 0;
        }

        if (!pooling_output_matches(top_blob, 3, outw, outh, channels, elemsize))
        {
            top_blob.create(outw, outh, channels, elemsize);
            if (top_blob.empty())
                return -100;
        }

        const dim3 block(16, 16);
        const dim3 grid((outw + block.x - 1) / block.x, (outh + block.y - 1) / block.y, channels);

        if (pooling_type == PoolMethod_MAX)
        {
            pooling_adaptive_kernel<true><<<grid, block>>>(
                static_cast<const float*>(bottom_blob.gpu_data),
                static_cast<float*>(top_blob.gpu_data),
                w, h, (int)bottom_blob.cstep, outw, outh, top_blob.cstep);
        }
        else
        {
            pooling_adaptive_kernel<false><<<grid, block>>>(
                static_cast<const float*>(bottom_blob.gpu_data),
                static_cast<float*>(top_blob.gpu_data),
                w, h, (int)bottom_blob.cstep, outw, outh, top_blob.cstep);
        }

        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    int pad_left_actual = pad_left;
    int pad_right_actual = pad_right;
    int pad_top_actual = pad_top;
    int pad_bottom_actual = pad_bottom;
    int wtailpad = 0;
    int htailpad = 0;

    if (pad_mode == 0)
    {
        const int wtail = (w + pad_left + pad_right - kernel_w) % stride_w;
        const int htail = (h + pad_top + pad_bottom - kernel_h) % stride_h;
        if (wtail != 0)
            wtailpad = stride_w - wtail;
        if (htail != 0)
            htailpad = stride_h - htail;
        pad_right_actual += wtailpad;
        pad_bottom_actual += htailpad;
    }
    else if (pad_mode == 2 || pad_mode == 3)
    {
        const int wpad = kernel_w + (w - 1) / stride_w * stride_w - w;
        const int hpad = kernel_h + (h - 1) / stride_h * stride_h - h;
        if (pad_mode == 2)
        {
            pad_left_actual = wpad / 2;
            pad_right_actual = wpad - wpad / 2;
            pad_top_actual = hpad / 2;
            pad_bottom_actual = hpad - hpad / 2;
        }
        else
        {
            pad_left_actual = wpad - wpad / 2;
            pad_right_actual = wpad / 2;
            pad_top_actual = hpad - hpad / 2;
            pad_bottom_actual = hpad / 2;
        }
    }

    const int border_w = w + pad_left_actual + pad_right_actual;
    const int border_h = h + pad_top_actual + pad_bottom_actual;
    const int outw = (border_w - kernel_w) / stride_w + 1;
    const int outh = (border_h - kernel_h) / stride_h + 1;
    if (outw <= 0 || outh <= 0)
        return -100;

    if (!pooling_output_matches(top_blob, 3, outw, outh, channels, elemsize))
    {
        top_blob.create(outw, outh, channels, elemsize);
        if (top_blob.empty())
            return -100;
    }

    if (kernel_w == 2 && kernel_h == 2)
    {
        return launch_pooling_window<2, 2>(bottom_blob, top_blob, pooling_type, avgpool_count_include_pad,
                                           kernel_w, kernel_h, stride_w, stride_h,
                                           pad_left_actual, pad_top_actual,
                                           pad_left, pad_right, pad_top, pad_bottom,
                                           outw, outh, border_w, border_h, wtailpad, htailpad);
    }
    if (kernel_w == 3 && kernel_h == 3)
    {
        return launch_pooling_window<3, 3>(bottom_blob, top_blob, pooling_type, avgpool_count_include_pad,
                                           kernel_w, kernel_h, stride_w, stride_h,
                                           pad_left_actual, pad_top_actual,
                                           pad_left, pad_right, pad_top, pad_bottom,
                                           outw, outh, border_w, border_h, wtailpad, htailpad);
    }

    return launch_pooling_window<0, 0>(bottom_blob, top_blob, pooling_type, avgpool_count_include_pad,
                                       kernel_w, kernel_h, stride_w, stride_h,
                                       pad_left_actual, pad_top_actual,
                                       pad_left, pad_right, pad_top, pad_bottom,
                                       outw, outh, border_w, border_h, wtailpad, htailpad);
}

} // namespace ncnn
