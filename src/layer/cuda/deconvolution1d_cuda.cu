// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution1d_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <climits>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct Deconvolution1DStorage16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    __device__ void operator=(float value)
    {
        bits = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
    }
};

static int deconvolution1d_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

struct Deconvolution1DCudaShape
{
    int raw_w;
    int out_w;
    int crop_left;
};

static int deconvolution1d_cuda_compute_shape(
    int w,
    int kernel_w,
    int dilation_w,
    int stride_w,
    int pad_left,
    int pad_right,
    int output_pad_right,
    int output_w,
    Deconvolution1DCudaShape& shape)
{
    const long long kernel_extent_w = (long long)dilation_w * (kernel_w - 1) + 1;
    const long long raw_w = (long long)(w - 1) * stride_w + kernel_extent_w + output_pad_right;
    if (raw_w <= 0 || raw_w > INT_MAX)
        return -100;

    shape.raw_w = (int)raw_w;
    shape.out_w = shape.raw_w;
    shape.crop_left = 0;

    if (pad_left > 0 || pad_right > 0)
    {
        const long long out_w = raw_w - pad_left - pad_right;
        if (out_w <= 0 || out_w > INT_MAX)
            return -100;

        shape.out_w = (int)out_w;
        shape.crop_left = pad_left;
    }
    else if (output_w > 0)
    {
        const int wcut = shape.raw_w - output_w;
        if (wcut < 0)
            return -100;

        if (pad_left == -233 || pad_right == -233)
        {
            shape.crop_left = wcut / 2;
        }
        else if (pad_left == -234 || pad_right == -234)
        {
            shape.crop_left = wcut - wcut / 2;
        }
        else
        {
            return -100;
        }

        shape.out_w = output_w;
    }

    return 0;
}

static __device__ __forceinline__ float deconvolution1d_cuda_activation(float v, int activation_type, float param0, float param1)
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

template<typename T, typename W>
__global__ void deconvolution1d_direct_kernel(
    const T* input,
    const W* weight,
    const W* bias,
    T* output,
    int w,
    int outw,
    int inch,
    int num_output,
    int kernel_w,
    int dynamic_weight,
    int weight_qstep,
    int weight_kstep,
    int dilation_w,
    int stride_w,
    int crop_left,
    int bias_term,
    int activation_type,
    float activation_param0,
    float activation_param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = outw * num_output;
    if (index >= total)
        return;

    const int oc = index / outw;
    const int ox = index - oc * outw;
    const int raw_x = ox + crop_left;

    float sum = bias_term ? bias[oc] : 0.f;
    const W* weight_oc = dynamic_weight ? weight + (size_t)oc * kernel_w : weight + (size_t)oc * kernel_w * inch;
    for (int q = 0; q < inch; q++)
    {
        const T* input_q = input + (size_t)q * w;
        const W* weight_q = weight_oc + (size_t)q * weight_qstep;
        for (int k = 0; k < kernel_w; k++)
        {
            const int sx_dilated = raw_x - k * dilation_w;
            if (sx_dilated < 0)
                break;
            if (sx_dilated % stride_w != 0)
                continue;

            const int sx = sx_dilated / stride_w;
            if (sx >= w)
                continue;

            sum += input_q[sx] * weight_q[k * weight_kstep];
        }
    }

    output[oc * outw + ox] = deconvolution1d_cuda_activation(sum, activation_type, activation_param0, activation_param1);
}

template<typename T>
__global__ void deconvolution1d_widen_kernel(const T* input, float* expanded, int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        expanded[i] = input[i];
}

template<typename T, typename W>
__global__ void deconvolution1d_col2im_kernel(
    const float* col,
    const W* bias,
    T* output,
    int w,
    int outw,
    int num_output,
    int kernel_w,
    int dilation_w,
    int stride_w,
    int crop_left,
    int bias_term,
    int activation_type,
    float activation_param0,
    float activation_param1)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = outw * num_output;
    if (index >= total)
        return;

    const int oc = index / outw;
    const int ox = index - oc * outw;
    const int raw_x = ox + crop_left;

    float sum = bias_term ? bias[oc] : 0.f;
    for (int k = 0; k < kernel_w; k++)
    {
        const int sx_dilated = raw_x - k * dilation_w;
        if (sx_dilated < 0)
            break;
        if (sx_dilated % stride_w != 0)
            continue;

        const int sx = sx_dilated / stride_w;
        if (sx >= w)
            continue;

        sum += col[((size_t)oc * kernel_w + k) * w + sx];
    }

    output[oc * outw + ox] = deconvolution1d_cuda_activation(sum, activation_type, activation_param0, activation_param1);
}

void* deconvolution1d_cuda_create_cublas_handle()
{
    cublasHandle_t handle = 0;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS)
        return 0;
    if (cublasSetStream(handle, 0) != CUBLAS_STATUS_SUCCESS
        || cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH) != CUBLAS_STATUS_SUCCESS)
    {
        cublasDestroy(handle);
        return 0;
    }

    return (void*)handle;
}

void deconvolution1d_cuda_destroy_cublas_handle(void* handle)
{
    if (handle)
        cublasDestroy((cublasHandle_t)handle);
}

template<typename T, typename W>
static int launch_deconvolution1d(
    const CudaMat& input_blob,
    const CudaMat& weight_data,
    const CudaMat& bias_data,
    int inch,
    int num_output,
    int kernel_w,
    int dilation_w,
    int stride_w,
    int pad_left,
    int pad_right,
    int output_pad_right,
    int output_w,
    int activation_type,
    float activation_param0,
    float activation_param1,
    bool dynamic_weight,
    void* cublas_handle,
    CudaMat& col_blob,
    CudaMat& output_blob,
    CudaAllocator* allocator)
{
    if (input_blob.empty() || weight_data.empty())
        return -100;
    if (inch <= 0 || num_output <= 0 || kernel_w <= 0 || dilation_w <= 0 || stride_w <= 0)
        return -100;

    Deconvolution1DCudaShape shape;
    int ret = deconvolution1d_cuda_compute_shape(
                  input_blob.w,
                  kernel_w,
                  dilation_w,
                  stride_w,
                  pad_left,
                  pad_right,
                  output_pad_right,
                  output_w,
                  shape);
    if (ret != 0)
        return ret;

    if (shape.out_w > INT_MAX / num_output || input_blob.w > INT_MAX / inch || kernel_w > INT_MAX / num_output)
        return -100;
    if (dynamic_weight && (weight_data.cstep < (size_t)num_output * kernel_w || weight_data.cstep > INT_MAX))
        return -100;

    const bool reuse_top_blob = !output_blob.empty()
                                && output_blob.allocator == allocator
                                && output_blob.gpu_data != input_blob.gpu_data
                                && output_blob.elemsize == sizeof(T)
                                && output_blob.w == shape.out_w
                                && output_blob.h == num_output
                                && output_blob.dims == 2;
    if (!reuse_top_blob)
    {
        output_blob.release();
        output_blob.create(shape.out_w, num_output, sizeof(T), allocator);
        if (output_blob.empty())
            return -100;
    }

    const T* input_ptr = static_cast<const T*>(input_blob.gpu_data);
    const W* bias_ptr = bias_data.empty() ? 0 : static_cast<const W*>(bias_data.gpu_data);
    T* output_ptr = static_cast<T*>(output_blob.gpu_data);

    const long long operations = (long long)shape.out_w * num_output * inch * kernel_w;
    const bool use_gemm = !dynamic_weight && cublas_handle && operations >= 131072;

    if (!use_gemm)
    {
        const int total = shape.out_w * num_output;
        const int threads = 256;
        const int blocks = (total - 1) / threads + 1;
        const int weight_qstep = dynamic_weight ? (int)weight_data.cstep : 1;
        const int weight_kstep = dynamic_weight ? 1 : inch;
        deconvolution1d_direct_kernel<<<blocks, threads>>>(
            input_ptr,
            static_cast<const W*>(weight_data.gpu_data),
            bias_ptr,
            output_ptr,
            input_blob.w,
            shape.out_w,
            inch,
            num_output,
            kernel_w,
            dynamic_weight ? 1 : 0,
            weight_qstep,
            weight_kstep,
            dilation_w,
            stride_w,
            shape.crop_left,
            bias_data.empty() ? 0 : 1,
            activation_type,
            activation_param0,
            activation_param1);

        return deconvolution1d_check_launch();
    }

    const int col_channels = kernel_w * num_output;
    // Append widened inputs to the FP32 column workspace for static SGEMM.
    if (sizeof(T) == 2u && col_channels > INT_MAX - inch)
        return -100;
    const int workspace_rows = col_channels + (sizeof(T) == 2u ? inch : 0);
    if (col_blob.empty() || col_blob.elemsize != sizeof(float) || col_blob.w != input_blob.w || col_blob.h != workspace_rows)
    {
        col_blob.release();
        col_blob.create(input_blob.w, workspace_rows, sizeof(float));
        if (col_blob.empty())
            return -100;
    }

    const float* gemm_input = static_cast<const float*>(input_blob.gpu_data);
    if (sizeof(T) == 2u)
    {
        float* expanded = static_cast<float*>(col_blob.gpu_data) + (size_t)input_blob.w * col_channels;
        const int count = input_blob.w * inch;
        const int threads_per_block = 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        deconvolution1d_widen_kernel<<<blocks_per_grid, threads_per_block>>>(input_ptr, expanded, count);
        ret = deconvolution1d_check_launch();
        if (ret != 0)
            return ret;
        gemm_input = expanded;
    }
    const float alpha = 1.f;
    const float beta = 0.f;
    const cublasStatus_t status = cublasSgemm(
                                      (cublasHandle_t)cublas_handle,
                                      CUBLAS_OP_N,
                                      CUBLAS_OP_N,
                                      input_blob.w,
                                      col_channels,
                                      inch,
                                      &alpha,
                                      gemm_input,
                                      input_blob.w,
                                      static_cast<const float*>(weight_data.gpu_data),
                                      inch,
                                      &beta,
                                      static_cast<float*>(col_blob.gpu_data),
                                      input_blob.w);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  cuBLAS SGEMM status %d", (int)status);
        return -233;
    }

    const int total = shape.out_w * num_output;
    const int threads = 256;
    const int blocks = (total - 1) / threads + 1;
    deconvolution1d_col2im_kernel<<<blocks, threads>>>(
        static_cast<const float*>(col_blob.gpu_data),
        bias_ptr,
        output_ptr,
        input_blob.w,
        shape.out_w,
        num_output,
        kernel_w,
        dilation_w,
        stride_w,
        shape.crop_left,
        bias_data.empty() ? 0 : 1,
        activation_type,
        activation_param0,
        activation_param1);

    return deconvolution1d_check_launch();
}

int deconvolution1d_cuda(
    const CudaMat& input_blob,
    const CudaMat& weight_data,
    const CudaMat& bias_data,
    int inch,
    int num_output,
    int kernel_w,
    int dilation_w,
    int stride_w,
    int pad_left,
    int pad_right,
    int output_pad_right,
    int output_w,
    int activation_type,
    float activation_param0,
    float activation_param1,
    bool dynamic_weight,
    void* cublas_handle,
    CudaMat& col_blob,
    CudaMat& output_blob,
    const Option& opt)
{
    if ((input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        || (weight_data.elemsize != 4u && (!dynamic_weight || weight_data.elemsize != input_blob.elemsize))
        || (!bias_data.empty() && bias_data.elemsize != weight_data.elemsize))
    {
        NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  incompatible input, weight or bias storage");
        return -1;
    }

    using FP16 = Deconvolution1DStorage16<false>;
    using BF16 = Deconvolution1DStorage16<true>;
    auto launch = launch_deconvolution1d<float, float>;
    if (input_blob.elemsize == 2u)
    {
        if (opt.use_bf16_storage)
            launch = weight_data.elemsize == 4u ? launch_deconvolution1d<BF16, float> : launch_deconvolution1d<BF16, BF16>;
        else
            launch = weight_data.elemsize == 4u ? launch_deconvolution1d<FP16, float> : launch_deconvolution1d<FP16, FP16>;
    }
    return launch(input_blob, weight_data, bias_data, inch, num_output, kernel_w, dilation_w, stride_w,
                  pad_left, pad_right, output_pad_right, output_w, activation_type, activation_param0,
                  activation_param1, dynamic_weight, cublas_handle, col_blob, output_blob, opt.blob_cudaallocator);
}

} // namespace ncnn

#endif // NCNN_CUDA
