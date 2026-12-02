// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution_cuda.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <climits>

namespace ncnn {

static __device__ __forceinline__ float deconvolution_cuda_activation(float v, int activation_type, float param0, float param1)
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

struct DeconvolutionCudaShape
{
    int raw_w;
    int raw_h;
    int out_w;
    int out_h;
    int crop_left;
    int crop_top;
};

static int deconvolution_cuda_compute_shape(
    int w, int h, int kernel_w, int kernel_h, int dilation_w, int dilation_h,
    int stride_w, int stride_h,
    int pad_left, int pad_right, int pad_top, int pad_bottom,
    int output_pad_right, int output_pad_bottom, int output_w, int output_h,
    DeconvolutionCudaShape& shape)
{
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;

    shape.raw_w = (w - 1) * stride_w + kernel_extent_w + output_pad_right;
    shape.raw_h = (h - 1) * stride_h + kernel_extent_h + output_pad_bottom;
    shape.out_w = shape.raw_w;
    shape.out_h = shape.raw_h;
    shape.crop_left = 0;
    shape.crop_top = 0;

    if (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0)
    {
        shape.out_w = shape.raw_w - pad_left - pad_right;
        shape.out_h = shape.raw_h - pad_top - pad_bottom;
        shape.crop_left = pad_left;
        shape.crop_top = pad_top;
    }
    else if (output_w > 0 && output_h > 0)
    {
        const int wcut = shape.raw_w - output_w;
        const int hcut = shape.raw_h - output_h;

        shape.out_w = output_w;
        shape.out_h = output_h;
        if (pad_left == -233 || pad_right == -233 || pad_top == -233 || pad_bottom == -233)
        {
            shape.crop_left = wcut / 2;
            shape.crop_top = hcut / 2;
        }
        else if (pad_left == -234 || pad_right == -234 || pad_top == -234 || pad_bottom == -234)
        {
            shape.crop_left = wcut - wcut / 2;
            shape.crop_top = hcut - hcut / 2;
        }
    }

    return shape.out_w > 0 && shape.out_h > 0 ? 0 : -100;
}

__global__ void deconvolution_col2im_kernel(
    const float* col,
    const float* bias,
    float* output,
    int inch,
    int h,
    int w,
    int outh,
    int outw,
    size_t out_cstep,
    int num_output,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int crop_left,
    int crop_top,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial_size = outw * outh;
    const int total = num_output * spatial_size;
    if (index >= total)
        return;

    const int oc = index / spatial_size;
    const int spatial = index - oc * spatial_size;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;

    float sum = bias_term ? bias[oc] : 0.f;
    const int raw_y = oy + crop_top;
    const int raw_x = ox + crop_left;
    const int maxk = kernel_w * kernel_h;
    const int n = h * w;
    for (int ky = 0; ky < kernel_h; ky++)
    {
        const int sy_dilated = raw_y - ky * dilation_h;
        if (sy_dilated < 0)
            break;
        if (sy_dilated % stride_h != 0)
            continue;

        const int sy = sy_dilated / stride_h;
        if (sy >= h)
            continue;

        for (int kx = 0; kx < kernel_w; kx++)
        {
            const int sx_dilated = raw_x - kx * dilation_w;
            if (sx_dilated < 0)
                break;
            if (sx_dilated % stride_w != 0)
                continue;

            const int sx = sx_dilated / stride_w;
            if (sx >= w)
                continue;

            const int col_offset = (oc * maxk + ky * kernel_w + kx) * n + sy * w + sx;
            sum += col[col_offset];
        }
    }

    output[(size_t)oc * out_cstep + spatial] = deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1);
}

__global__ void deconvolution_dynamic_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    size_t in_cstep,
    size_t weight_cstep,
    size_t out_cstep,
    int inch,
    int h,
    int w,
    int outh,
    int outw,
    int num_output,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int crop_left,
    int crop_top,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial_size = outw * outh;
    const int total = num_output * spatial_size;
    if (index >= total)
        return;

    const int oc = index / spatial_size;
    const int spatial = index - oc * spatial_size;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;
    const int raw_y = oy + crop_top;
    const int raw_x = ox + crop_left;
    const int maxk = kernel_w * kernel_h;

    float sum = bias_term ? bias[oc] : 0.f;
    for (int q = 0; q < inch; q++)
    {
        const float* inptr = input + (size_t)q * in_cstep;
        const float* kptr = weight + (size_t)q * weight_cstep + (size_t)oc * maxk;

        for (int ky = 0; ky < kernel_h; ky++)
        {
            const int sy_dilated = raw_y - ky * dilation_h;
            if (sy_dilated < 0)
                break;
            if (sy_dilated % stride_h != 0)
                continue;

            const int sy = sy_dilated / stride_h;
            if (sy >= h)
                continue;

            for (int kx = 0; kx < kernel_w; kx++)
            {
                const int sx_dilated = raw_x - kx * dilation_w;
                if (sx_dilated < 0)
                    break;
                if (sx_dilated % stride_w != 0)
                    continue;

                const int sx = sx_dilated / stride_w;
                if (sx >= w)
                    continue;

                sum += inptr[sy * w + sx] * kptr[ky * kernel_w + kx];
            }
        }
    }

    output[(size_t)oc * out_cstep + spatial] = deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1);
}

void* deconvolution_cuda_create_cublas_handle()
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

void deconvolution_cuda_destroy_cublas_handle(void* handle)
{
    if (handle)
        cublasDestroy((cublasHandle_t)handle);
}

int Deconvolution_cuda::forward_cuda(
    const CudaMat& bottom_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int inch,
    CudaMat& top_blob) const
{
    if (bottom_blob.dims != 2 && bottom_blob.dims != 3)
        return -100;
    if (bottom_blob.elemsize != sizeof(float) || weight_blob.elemsize != sizeof(float))
        return -100;

    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int maxk = kernel_w * kernel_h;
    const int n = w * h;
    const int m = maxk * num_output;
    if (w <= 0 || h <= 0 || inch <= 0 || n <= 0 || m <= 0)
        return -100;
    if ((size_t)n * m > (size_t)INT_MAX)
        return -100;

    DeconvolutionCudaShape shape;
    int ret = deconvolution_cuda_compute_shape(
                  w, h, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h,
                  pad_left, pad_right, pad_top, pad_bottom,
                  output_pad_right, output_pad_bottom, output_w, output_h, shape);
    if (ret != 0)
        return ret;

    const bool reuse_top_blob = !top_blob.empty()
                                && top_blob.gpu_data != bottom_blob.gpu_data
                                && top_blob.elemsize == sizeof(float)
                                && top_blob.w == shape.out_w
                                && top_blob.h == shape.out_h
                                && top_blob.c == num_output;
    if (!reuse_top_blob)
    {
        top_blob.release();
        top_blob.create(shape.out_w, shape.out_h, num_output, sizeof(float));
        if (top_blob.empty())
            return -100;
    }

    const int col_size = n * m;
    if (col_blob.empty() || col_blob.elemsize != sizeof(float) || col_blob.w != col_size)
    {
        col_blob.release();
        col_blob.create(col_size, sizeof(float));
        if (col_blob.empty())
            return -100;
    }

    const float alpha = 1.f;
    const float beta = 0.f;
    const cublasStatus_t status = cublasSgemm(
                                      (cublasHandle_t)cublas_handle,
                                      CUBLAS_OP_N,
                                      CUBLAS_OP_N,
                                      n,
                                      m,
                                      inch,
                                      &alpha,
                                      static_cast<const float*>(bottom_blob.gpu_data),
                                      (int)bottom_blob.cstep,
                                      static_cast<const float*>(weight_blob.gpu_data),
                                      inch,
                                      &beta,
                                      static_cast<float*>(col_blob.gpu_data),
                                      n);
    if (status != CUBLAS_STATUS_SUCCESS)
        return -1;

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    const int total = num_output * shape.out_w * shape.out_h;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    deconvolution_col2im_kernel<<<blocks, threads>>>(
        static_cast<const float*>(col_blob.gpu_data),
        bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0,
        static_cast<float*>(top_blob.gpu_data),
        inch,
        h,
        w,
        shape.out_h,
        shape.out_w,
        top_blob.cstep,
        num_output,
        kernel_w,
        kernel_h,
        dilation_w,
        dilation_h,
        stride_w,
        stride_h,
        shape.crop_left,
        shape.crop_top,
        bias_term,
        activation_type,
        act_param0,
        act_param1);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int Deconvolution_cuda::forward_dynamic(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs) const
{
    if (bottom_blobs.size() < 2 || (bias_term && bottom_blobs.size() < 3))
        return -100;

    const CudaMat& bottom_blob = bottom_blobs[0];
    const CudaMat& weight = bottom_blobs[1];
    if ((bottom_blob.dims != 2 && bottom_blob.dims != 3) || bottom_blob.elemsize != sizeof(float))
        return -100;
    if (weight.dims != 4 || weight.elemsize != sizeof(float))
        return -100;
    if (bias_term && (bottom_blobs[2].dims != 1 || bottom_blobs[2].elemsize != sizeof(float)))
        return -100;

    const int w = bottom_blob.w;
    const int h = bottom_blob.h;
    const int inch = bottom_blob.dims == 3 ? bottom_blob.c : 1;
    const int outch = weight.d;
    const int kernel_h = weight.h;
    const int kernel_w = weight.w;
    if (weight.c != inch || outch <= 0 || kernel_w <= 0 || kernel_h <= 0)
        return -100;

    DeconvolutionCudaShape shape;
    int ret = deconvolution_cuda_compute_shape(
                  w, h, kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h,
                  pad_left, pad_right, pad_top, pad_bottom,
                  output_pad_right, output_pad_bottom, output_w, output_h, shape);
    if (ret != 0)
        return ret;

    top_blobs.resize(1);
    CudaMat& top_blob = top_blobs[0];
    top_blob.release();
    top_blob.create(shape.out_w, shape.out_h, outch, sizeof(float));
    if (top_blob.empty())
        return -100;

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    const int total = outch * shape.out_w * shape.out_h;
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    deconvolution_dynamic_kernel<<<blocks, threads>>>(
        static_cast<const float*>(bottom_blob.gpu_data),
        static_cast<const float*>(weight.gpu_data),
        bias_term ? static_cast<const float*>(bottom_blobs[2].gpu_data) : 0,
        static_cast<float*>(top_blob.gpu_data),
        bottom_blob.cstep,
        weight.cstep,
        top_blob.cstep,
        inch,
        h,
        w,
        shape.out_h,
        shape.out_w,
        outch,
        kernel_w,
        kernel_h,
        dilation_w,
        dilation_h,
        stride_w,
        stride_h,
        shape.crop_left,
        shape.crop_top,
        bias_term,
        activation_type,
        act_param0,
        act_param1);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace ncnn
