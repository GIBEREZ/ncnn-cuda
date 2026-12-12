// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution1d_cuda.h"

#if NCNN_CUDA

#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ncnn {

Convolution1D_cuda::~Convolution1D_cuda()
{
    if (cublas_handle)
    {
        cublasDestroy((cublasHandle_t)cublas_handle);
        cublas_handle = 0;
    }
}

static __device__ __forceinline__ float convolution1d_activation(float v, int activation_type, float param0, float param1)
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

__global__ void convolution1d_im2col_kernel(
    const float* input,
    float* col,
    int inch,
    int inw,
    int in_cstep,
    int outw,
    int kernel_w,
    int stride_w,
    int dilation_w,
    int pad_left,
    float pad_value,
    int col_tiles)
{
    const int tile = blockIdx.x * blockDim.x + threadIdx.x;
    const int k = blockIdx.y;
    if (tile >= col_tiles)
        return;

    const int q = k / kernel_w;
    const int kx = k - q * kernel_w;
    const int x0 = tile * 4;
    const int input_channel_base = q * in_cstep;
    const int kernel_offset = kx * dilation_w - pad_left;
    float* outptr = col + (size_t)k * outw + x0;

#pragma unroll
    for (int t = 0; t < 4; t++)
    {
        const int x = x0 + t;
        if (x >= outw)
            break;

        const int ix = kernel_offset + x * stride_w;
        outptr[t] = (unsigned)ix < (unsigned)inw ? input[input_channel_base + ix] : pad_value;
    }
}

__global__ void convolution1d_bias_activation_kernel(
    float* output,
    const float* bias,
    int outw,
    int num_output,
    int bias_term,
    int activation_type,
    float param0,
    float param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = outw * num_output;
    if (index >= total)
        return;

    const int oc = index / outw;
    float v = output[index];
    if (bias_term)
        v += bias[oc];

    output[index] = convolution1d_activation(v, activation_type, param0, param1);
}

static int convolution1d_compute_output_width(
    int inw,
    int kernel_w,
    int dilation_w,
    int stride_w,
    int pad_left,
    int pad_right,
    int& effective_pad_left)
{
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    effective_pad_left = 0;

    if (pad_left > 0 || pad_right > 0)
    {
        effective_pad_left = pad_left;
        return (inw + pad_left + pad_right - kernel_extent_w) / stride_w + 1;
    }

    if (pad_left == -233 && pad_right == -233)
    {
        const int wpad = kernel_extent_w + (inw - 1) / stride_w * stride_w - inw;
        effective_pad_left = wpad > 0 ? wpad / 2 : 0;
        return (inw + (wpad > 0 ? wpad : 0) - kernel_extent_w) / stride_w + 1;
    }

    if (pad_left == -234 && pad_right == -234)
    {
        const int wpad = kernel_extent_w + (inw - 1) / stride_w * stride_w - inw;
        effective_pad_left = wpad > 0 ? wpad - wpad / 2 : 0;
        return (inw + (wpad > 0 ? wpad : 0) - kernel_extent_w) / stride_w + 1;
    }

    return (inw - kernel_extent_w) / stride_w + 1;
}

int Convolution1D_cuda::convolution1d_cuda(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int output_channels,
    int kernel_size,
    CudaMat& output_blob) const
{
    if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
        return -100;
    if (input_blob.elemsize != sizeof(float) || weight_blob.elemsize != sizeof(float))
        return -100;
    if (input_blob.dims != 1 && input_blob.dims != 2)
        return -100;

    const int inw = input_blob.w;
    const int inch = input_blob.dims == 2 ? input_blob.h : 1;
    const int in_cstep = input_blob.dims == 2 ? inw : 1;

    int effective_pad_left = 0;
    const int outw = convolution1d_compute_output_width(inw, kernel_size, dilation_w, stride_w, pad_left, pad_right, effective_pad_left);
    if (outw <= 0 || inch <= 0 || output_channels <= 0)
        return -100;

    const int K = inch * kernel_size;

    if (output_blob.empty() || output_blob.dims != 2 || output_blob.w != outw || output_blob.h != output_channels || output_blob.elemsize != sizeof(float) || output_blob.gpu_data == input_blob.gpu_data)
    {
        CudaMat output;
        output.create(outw, output_channels, sizeof(float));
        if (output.empty())
            return -100;

        output_blob = output;
    }

    if (workspace_blob.empty() || workspace_blob.dims != 2 || workspace_blob.w != outw || workspace_blob.h != K)
    {
        CudaMat workspace;
        workspace.create(outw, K, sizeof(float));
        if (workspace.empty())
            return -100;

        workspace_blob = workspace;
    }

    const int col_tiles = (outw + 3) / 4;
    const dim3 im2col_grid((col_tiles + 127) / 128, K);
    convolution1d_im2col_kernel<<<im2col_grid, 128>>>(
        static_cast<const float*>(input_blob.gpu_data),
        static_cast<float*>(workspace_blob.gpu_data),
        inch,
        inw,
        in_cstep,
        outw,
        kernel_size,
        stride_w,
        dilation_w,
        effective_pad_left,
        pad_value,
        col_tiles);

    const cudaError_t im2col_error = cudaGetLastError();
    if (im2col_error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  im2col launch failed  %s", cudaGetErrorString(im2col_error));
        return -1;
    }

    cublasHandle_t handle = (cublasHandle_t)cublas_handle;
    if (!handle)
    {
        if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
            return -233;
        if (cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
        {
            cublasDestroy(handle);
            return -233;
        }
        cublas_handle = handle;
    }

    const float alpha = 1.f;
    const float beta = 0.f;
    const int weight_ld = weight_blob.dims == 3 ? (int)weight_blob.cstep : K;
    const cublasStatus_t status = cublasSgemm(
                                       handle,
                                       CUBLAS_OP_N,
                                       CUBLAS_OP_N,
                                       outw,
                                       output_channels,
                                       K,
                                       &alpha,
                                       static_cast<const float*>(workspace_blob.gpu_data),
                                       outw,
                                       static_cast<const float*>(weight_blob.gpu_data),
                                       weight_ld,
                                       &beta,
                                       static_cast<float*>(output_blob.gpu_data),
                                       outw);
    if (status != CUBLAS_STATUS_SUCCESS)
        return -233;

    float param0 = 0.f;
    float param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        param1 = activation_params[1];

    const int total = outw * output_channels;
    convolution1d_bias_activation_kernel<<<(total + 255) / 256, 256>>>(
        static_cast<float*>(output_blob.gpu_data),
        bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
        outw,
        output_channels,
        bias_term,
        activation_type,
        param0,
        param1);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  bias and activation launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
