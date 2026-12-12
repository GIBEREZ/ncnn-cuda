// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "interp_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

__global__ void interp_fill_vec_kernel(const float* bottom, float* top, int outw, int outh, size_t top_cstep)
{
    const int q = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= outw * outh)
        return;

    top[(size_t)q * top_cstep + i] = bottom[q];
}

__global__ void interp_nearest_kernel(const float* bottom, float* top,
                                      int w, int h, int outw, int outh,
                                      size_t bottom_cstep, size_t top_cstep,
                                      float scale_x, float scale_y, int dims)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y;
    const int q = dims == 2 ? 0 : blockIdx.z;
    if (ox >= outw || oy >= outh)
        return;

    const int sx = min(static_cast<int>(ox * scale_x), w - 1);
    const int sy = dims == 2 ? oy : min(static_cast<int>(oy * scale_y), h - 1);
    top[(size_t)q * top_cstep + (size_t)oy * outw + ox] = __ldg(bottom + (size_t)q * bottom_cstep + (size_t)sy * w + sx);
}

// YOLO-style 2x nearest upsampling reads each input pixel once and writes one 2x2 output tile.
__global__ void interp_nearest_2x_kernel(const float* bottom, float* top,
                                         int w, int h, size_t bottom_cstep, size_t top_cstep)
{
    const int q = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int size = w * h;
    if (i >= size)
        return;

    const int y = i / w;
    const int x = i - y * w;
    const float v = __ldg(bottom + (size_t)q * bottom_cstep + i);
    const float2 vv = make_float2(v, v);

    const size_t out_offset = (size_t)q * top_cstep + (size_t)(y * 2) * (w * 2) + x * 2;
    *reinterpret_cast<float2*>(top + out_offset) = vv;
    *reinterpret_cast<float2*>(top + out_offset + w * 2) = vv;
}

__device__ __forceinline__ int interp_clamp_index(int v, int size)
{
    return max(0, min(v, size - 1));
}

__device__ __forceinline__ void interp_linear_coeffs(int size, int dst, float scale, int align_corner, int& src, float& frac)
{
    float x = align_corner ? dst * scale : (dst + 0.5f) * scale - 0.5f;
    src = static_cast<int>(floorf(x));
    frac = x - src;

    if (src < 0)
    {
        src = 0;
        frac = 0.f;
    }
    if (src >= size - 1)
    {
        src = size - 2;
        frac = 1.f;
    }
}

__device__ __forceinline__ void interp_cubic_weights(float x, float* coeffs)
{
    const float A = -0.75f;

    const float x0 = x + 1.f;
    const float x1 = x;
    const float x2 = 1.f - x;

    coeffs[0] = A * x0 * x0 * x0 - 5.f * A * x0 * x0 + 8.f * A * x0 - 4.f * A;
    coeffs[1] = (A + 2.f) * x1 * x1 * x1 - (A + 3.f) * x1 * x1 + 1.f;
    coeffs[2] = (A + 2.f) * x2 * x2 * x2 - (A + 3.f) * x2 * x2 + 1.f;
    coeffs[3] = 1.f - coeffs[0] - coeffs[1] - coeffs[2];
}

__device__ __forceinline__ void interp_cubic_coeffs(int size, int dst, float scale, int align_corner, int& src, float* coeffs)
{
    float x = align_corner ? dst * scale : (dst + 0.5f) * scale - 0.5f;
    src = static_cast<int>(floorf(x));
    x -= src;

    interp_cubic_weights(x, coeffs);

    if (size < 4)
        return;

    if (src <= -1)
    {
        src = 1;
        coeffs[0] = 1.f - coeffs[3];
        coeffs[1] = coeffs[3];
        coeffs[2] = 0.f;
        coeffs[3] = 0.f;
    }
    if (src == 0)
    {
        src = 1;
        coeffs[0] += coeffs[1];
        coeffs[1] = coeffs[2];
        coeffs[2] = coeffs[3];
        coeffs[3] = 0.f;
    }
    if (src == size - 2)
    {
        src = size - 3;
        coeffs[3] += coeffs[2];
        coeffs[2] = coeffs[1];
        coeffs[1] = coeffs[0];
        coeffs[0] = 0.f;
    }
    if (src >= size - 1)
    {
        src = size - 3;
        coeffs[3] = 1.f - coeffs[0];
        coeffs[2] = coeffs[0];
        coeffs[1] = 0.f;
        coeffs[0] = 0.f;
    }
}

__global__ void interp_bilinear_kernel(const float* bottom, float* top,
                                       int w, int h, int outw, int outh,
                                       size_t bottom_cstep, size_t top_cstep,
                                       float scale_x, float scale_y, int align_corner, int dims)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = dims == 2 ? 0 : blockIdx.y;
    if (index >= outw * outh)
        return;

    const int oy = index / outw;
    const int ox = index - oy * outw;
    int sx;
    float fx;
    if (w == 1)
    {
        sx = 0;
        fx = 0.f;
    }
    else
    {
        interp_linear_coeffs(w, ox, scale_x, align_corner, sx, fx);
    }

    int sy = oy;
    float fy = 0.f;
    if (dims == 3 && h > 1)
        interp_linear_coeffs(h, oy, scale_y, align_corner, sy, fy);

    const float* channel = bottom + (size_t)q * bottom_cstep;
    const int y0 = interp_clamp_index(sy, h);
    const int y1 = interp_clamp_index(sy + 1, h);

    const float a0 = __ldg(channel + (size_t)y0 * w + sx);
    const float a1 = __ldg(channel + (size_t)y0 * w + interp_clamp_index(sx + 1, w));
    const float b0 = __ldg(channel + (size_t)y1 * w + sx);
    const float b1 = __ldg(channel + (size_t)y1 * w + interp_clamp_index(sx + 1, w));

    const float row0 = a0 * (1.f - fx) + a1 * fx;
    const float row1 = b0 * (1.f - fx) + b1 * fx;
    top[(size_t)q * top_cstep + (size_t)oy * outw + ox] = row0 * (1.f - fy) + row1 * fy;
}

__global__ void interp_bicubic_kernel(const float* bottom, float* top,
                                      int w, int h, int outw, int outh,
                                      size_t bottom_cstep, size_t top_cstep,
                                      float scale_x, float scale_y, int align_corner, int dims)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int q = dims == 2 ? 0 : blockIdx.y;
    if (index >= outw * outh)
        return;

    const int oy = index / outw;
    const int ox = index - oy * outw;
    int sx;
    float alpha[4];
    interp_cubic_coeffs(w, ox, scale_x, align_corner, sx, alpha);

    int sy = oy;
    float beta[4] = {1.f, 0.f, 0.f, 0.f};
    if (dims == 3)
        interp_cubic_coeffs(h, oy, scale_y, align_corner, sy, beta);

    const float* channel = bottom + (size_t)q * bottom_cstep;
    float v = 0.f;
    for (int i = 0; i < 4; i++)
    {
        const int iy = dims == 2 ? oy : interp_clamp_index(sy + i - 1, h);
        float row = 0.f;
        for (int j = 0; j < 4; j++)
        {
            const int ix = interp_clamp_index(sx + j - 1, w);
            row += __ldg(channel + (size_t)iy * w + ix) * alpha[j];
        }
        v += row * beta[i];
    }

    top[(size_t)q * top_cstep + (size_t)oy * outw + ox] = v;
}

int interp_cuda(const CudaMat& input_blob, CudaMat& output_blob, int resize_type,
                        float scale_x, float scale_y, int align_corner)
{
    const int dims = input_blob.dims;
    const int w = input_blob.w;
    const int h = input_blob.h;
    const int outw = output_blob.w;
    const int output_h = output_blob.h;
    const int channels = output_blob.c;
    const float* bottom = static_cast<const float*>(input_blob.gpu_data);
    float* top = static_cast<float*>(output_blob.gpu_data);

    if (dims == 1)
    {
        const dim3 block(256);
        const dim3 grid((outw * output_h + block.x - 1) / block.x, w);
        interp_fill_vec_kernel<<<grid, block>>>(bottom, top, outw, output_h, output_blob.cstep);
    }
    else if (resize_type == 1)
    {
        if (dims == 3 && scale_x == 0.5f && scale_y == 0.5f && outw == 2LL * w && output_h == 2LL * h)
        {
            const dim3 block(256);
            const dim3 grid((w * h + block.x - 1) / block.x, channels);
            interp_nearest_2x_kernel<<<grid, block>>>(
                bottom, top, w, h, input_blob.cstep, output_blob.cstep);
        }
        else
        {
            const dim3 block(32);
            const dim3 grid((outw + block.x - 1) / block.x, output_h, channels);
            interp_nearest_kernel<<<grid, block>>>(
                bottom, top, w, h, outw, output_h, input_blob.cstep, output_blob.cstep,
                scale_x, scale_y, dims);
        }
    }
    else if (resize_type == 2)
    {
        const dim3 block(256);
        const dim3 grid((outw * output_h + block.x - 1) / block.x, channels);
        interp_bilinear_kernel<<<grid, block>>>(
            bottom, top, w, h, outw, output_h, input_blob.cstep, output_blob.cstep,
            scale_x, scale_y, align_corner, dims);
    }
    else if (resize_type == 3)
    {
        const dim3 block(256);
        const dim3 grid((outw * output_h + block.x - 1) / block.x, channels);
        interp_bicubic_kernel<<<grid, block>>>(
            bottom, top, w, h, outw, output_h, input_blob.cstep, output_blob.cstep,
            scale_x, scale_y, align_corner, dims);
    }
    else
    {
        return -1;
    }

    return static_cast<int>(cudaGetLastError());
}

} // namespace ncnn

#endif // NCNN_CUDA
