// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution_cuda.h"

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

int Convolution_cuda::Convolution_cuda_forward(
    const CudaMat& input_blob,
    CudaMat& output_blob,
    const Option& opt) const
{
    if (input_blob.empty() || input_blob.elemsize != sizeof(float) || weight_blob.empty() || weight_blob.elemsize != sizeof(float))
        return -100;

    int inch = 1;
    int inh = 1;
    int inw = input_blob.w;
    int batch = 1;

    if (input_blob.dims == 2)
    {
        inh = input_blob.h;
    }
    else if (input_blob.dims == 3)
    {
        inch = input_blob.c;
        inh = input_blob.h;
    }
    else if (input_blob.dims == 4)
    {
        batch = input_blob.d;
        inch = input_blob.c;
        inh = input_blob.h;
    }

    const int K = weight_data_size / num_output;
    const int inch_from_weight = K / (kernel_h * kernel_w);
    if (inch_from_weight <= 0 || K % (kernel_h * kernel_w) != 0)
        return -100;
    inch = inch_from_weight;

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
        return ret;

    const int N = outw * outh;
    const int M = num_output;

    const int required_dims = input_blob.dims == 4 ? 4 : 3;
    if (output_blob.empty() || output_blob.dims != required_dims || output_blob.w != outw || output_blob.h != outh ||
            (required_dims == 3 && output_blob.c != M) ||
            (required_dims == 4 && (output_blob.d != batch || output_blob.c != M)) ||
            output_blob.elemsize != sizeof(float))
    {
        output_blob.release();
        if (required_dims == 4)
            output_blob.create(outw, outh, batch, M, sizeof(float));
        else
            output_blob.create(outw, outh, M, sizeof(float));
    }
    if (output_blob.empty())
        return -100;

    cublasHandle_t handle = (cublasHandle_t)cublas_handle;
    if (!handle)
        return -233;

    const float alpha = 1.f;
    const float beta = 0.f;
    const int in_cstep = (int)input_blob.cstep;
    const int out_cstep = (int)output_blob.cstep;
    const bool is_1x1s1d1 = kernel_w == 1 && kernel_h == 1 && stride_w == 1 && stride_h == 1 && dilation_w == 1 && dilation_h == 1;
    const bool no_padding = pad_left == 0 && pad_right == 0 && pad_top == 0 && pad_bottom == 0;
    const bool use_winograd23 = kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1 &&
                                dilation_w == 1 && dilation_h == 1 && inch >= 16 && M >= 16 && N >= 1024;

    const int winograd_block_w = (outw + CONVOLUTION_CUDA_WINOGRAD_TILE - 1) / CONVOLUTION_CUDA_WINOGRAD_TILE;
    const int winograd_block_h = (outh + CONVOLUTION_CUDA_WINOGRAD_TILE - 1) / CONVOLUTION_CUDA_WINOGRAD_TILE;
    const int winograd_block_count = winograd_block_w * winograd_block_h;
    const int winograd_input_size = CONVOLUTION_CUDA_WINOGRAD_SIZE * inch * winograd_block_count;
    const int winograd_output_size = CONVOLUTION_CUDA_WINOGRAD_SIZE * M * winograd_block_count;
    const int winograd_weight_size = CONVOLUTION_CUDA_WINOGRAD_SIZE * M * inch;

    if (use_winograd23)
    {
        if (winograd_weight_blob.empty() || winograd_weight_blob.elemsize != sizeof(float) ||
                winograd_weight_blob.total() != winograd_weight_size)
        {
            winograd_weight_blob.release();
            winograd_weight_blob.create(winograd_weight_size, sizeof(float));
            if (winograd_weight_blob.empty())
                return -100;

            const int total = winograd_weight_size;
            convolution_cuda_winograd23_weight_kernel<<<(total + 255) / 256, 256>>>(
                static_cast<const float*>(weight_blob.gpu_data),
                static_cast<float*>(winograd_weight_blob.gpu_data),
                inch, M);
            if (cudaGetLastError() != cudaSuccess)
                return -1;
        }

        if (workspace_blob.empty() || workspace_blob.elemsize != sizeof(float) || workspace_blob.total() != winograd_input_size)
        {
            workspace_blob.release();
            workspace_blob.create(winograd_input_size, sizeof(float));
        }
        if (winograd_output_blob.empty() || winograd_output_blob.elemsize != sizeof(float) || winograd_output_blob.total() != winograd_output_size)
        {
            winograd_output_blob.release();
            winograd_output_blob.create(winograd_output_size, sizeof(float));
        }
        if (workspace_blob.empty() || winograd_output_blob.empty())
            return -100;
    }
    else if (!is_1x1s1d1 || !no_padding)
    {
        if (workspace_blob.empty() || workspace_blob.dims != 2 || workspace_blob.w != N || workspace_blob.h != K || workspace_blob.elemsize != sizeof(float))
        {
            workspace_blob.release();
            workspace_blob.create(N, K, sizeof(float));
        }
        if (workspace_blob.empty())
            return -100;
    }

    const float* input_data = static_cast<const float*>(input_blob.gpu_data);
    float* output_data = static_cast<float*>(output_blob.gpu_data);

    for (int b = 0; b < batch; b++)
    {
        const float* input_b = input_data + (size_t)b * inch * in_cstep;
        float* output_b = output_data + (size_t)b * M * out_cstep;

        if (use_winograd23)
        {
            float param0 = 0.f;
            float param1 = 0.f;
            if (activation_type == 2 || activation_type == 3 || activation_type == 6)
                param0 = activation_params[0];
            if (activation_type == 3 || activation_type == 6)
                param1 = activation_params[1];

            const int input_total = inch * winograd_block_count;
            convolution_cuda_winograd23_input_kernel<<<(input_total + 255) / 256, 256>>>(
                input_b,
                static_cast<float*>(workspace_blob.gpu_data),
                inch, inh, inw, in_cstep,
                outh, outw,
                effective_pad_top, effective_pad_left,
                winograd_block_count,
                winograd_block_w,
                pad_value);
            if (cudaGetLastError() != cudaSuccess)
                return -1;

            const float alpha = 1.f;
            const float beta = 0.f;
            const cublasStatus_t gemm_status = cublasSgemmStridedBatched(
                                                   handle,
                                                   CUBLAS_OP_N, CUBLAS_OP_N,
                                                   winograd_block_count, M, inch,
                                                   &alpha,
                                                   static_cast<const float*>(workspace_blob.gpu_data), winograd_block_count,
                                                   (long long)inch * winograd_block_count,
                                                   static_cast<const float*>(winograd_weight_blob.gpu_data), inch,
                                                   (long long)M * inch,
                                                   &beta,
                                                   static_cast<float*>(winograd_output_blob.gpu_data), winograd_block_count,
                                                   (long long)M * winograd_block_count,
                                                   CONVOLUTION_CUDA_WINOGRAD_SIZE);
            if (gemm_status != CUBLAS_STATUS_SUCCESS)
                return -233;

            const int output_total = M * winograd_block_count;
            convolution_cuda_winograd23_output_kernel<<<(output_total + 255) / 256, 256>>>(
                static_cast<const float*>(winograd_output_blob.gpu_data),
                bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
                output_b,
                M, outh, outw, out_cstep,
                winograd_block_count,
                winograd_block_w,
                bias_term, activation_type,
                param0, param1);
            if (cudaGetLastError() != cudaSuccess)
                return -1;

            continue;
        }

        const float* col_data = input_b;
        int col_ld = in_cstep;
        if (!is_1x1s1d1 || !no_padding)
        {
            const dim3 block(32, 16);
            const dim3 grid((N + 255) / 256, (K + 15) / 16);
            convolution_cuda_im2col_vec4_kernel<<<grid, block>>>(
                input_b,
                static_cast<float*>(workspace_blob.gpu_data),
                inch, inh, inw, in_cstep,
                outh, outw,
                kernel_h, kernel_w,
                stride_h, stride_w,
                dilation_h, dilation_w,
                effective_pad_top, effective_pad_left,
                K, N, pad_value);

            if (cudaGetLastError() != cudaSuccess)
                return -1;

            col_data = static_cast<const float*>(workspace_blob.gpu_data);
            col_ld = N;
        }

        const cublasStatus_t status = cublasSgemm(
                                          handle,
                                          CUBLAS_OP_N, CUBLAS_OP_N,
                                          N, M, K,
                                          &alpha,
                                          col_data, col_ld,
                                          static_cast<const float*>(weight_blob.gpu_data), K,
                                          &beta,
                                          output_b, out_cstep);
        if (status != CUBLAS_STATUS_SUCCESS)
            return -233;
    }

    if (!use_winograd23 && (bias_term || activation_type != 0))
    {
        float param0 = 0.f;
        float param1 = 0.f;
        if (activation_type == 2 || activation_type == 3 || activation_type == 6)
            param0 = activation_params[0];
        if (activation_type == 3 || activation_type == 6)
            param1 = activation_params[1];

        const int total = M * N * batch;
        const int threads = 256;
        convolution_cuda_bias_activation_kernel<<<(total + threads - 1) / threads, threads>>>(
            output_data,
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
            M, outh, outw, out_cstep,
            bias_term, activation_type,
            param0, param1);

        if (cudaGetLastError() != cudaSuccess)
            return -1;
    }

    return 0;
}

} // namespace ncnn
