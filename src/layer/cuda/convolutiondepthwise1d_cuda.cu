// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise1d_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cuda_runtime.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct ConvolutionDepthWise1DStorage16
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

static int convolutiondepthwise1d_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static __device__ __forceinline__ float convolutiondepthwise1d_activation(float v, int activation_type, float param0, float param1)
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

template<typename T>
static __device__ __forceinline__ float convolutiondepthwise1d_load_guarded(const T* row, int x, int w, float pad_value)
{
    return (unsigned)x < (unsigned)w ? row[x] : pad_value;
}

template<typename T, typename W>
__global__ void convolutiondepthwise1d_depthwise_kernel(
    const T* input,
    T* output,
    const W* weight,
    const W* bias,
    size_t weight_channel_stride,
    int inw,
    int outw,
    int kernel_w,
    int stride_w,
    int dilation_w,
    int pad_left,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int channel = blockIdx.y;
    if (ox >= outw)
        return;

    const T* inptr = input + (size_t)channel * inw;
    const W* kptr = weight + (size_t)channel * weight_channel_stride;
    float sum = bias_term ? bias[channel] : 0.f;

    for (int k = 0; k < kernel_w; k++)
    {
        const int ix = ox * stride_w + k * dilation_w - pad_left;
        sum += convolutiondepthwise1d_load_guarded(inptr, ix, inw, pad_value) * kptr[k];
    }

    output[(size_t)channel * outw + ox] = convolutiondepthwise1d_activation(sum, activation_type, act_param0, act_param1);
}

template<typename T, typename W>
__global__ void convolutiondepthwise1d_depthwise_3x_kernel(
    const T* input,
    T* output,
    const W* weight,
    const W* bias,
    size_t weight_channel_stride,
    int inw,
    int outw,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int channel = blockIdx.y;
    if (ox >= outw)
        return;

    const T* inptr = input + (size_t)channel * inw;
    const W* kptr = weight + (size_t)channel * weight_channel_stride;
    float sum = bias_term ? bias[channel] : 0.f;

    if (ox >= 1 && ox + 1 < inw)
    {
        sum += inptr[ox - 1] * kptr[0];
        sum += inptr[ox] * kptr[1];
        sum += inptr[ox + 1] * kptr[2];
    }
    else
    {
        sum += convolutiondepthwise1d_load_guarded(inptr, ox - 1, inw, pad_value) * kptr[0];
        sum += convolutiondepthwise1d_load_guarded(inptr, ox, inw, pad_value) * kptr[1];
        sum += convolutiondepthwise1d_load_guarded(inptr, ox + 1, inw, pad_value) * kptr[2];
    }

    output[(size_t)channel * outw + ox] = convolutiondepthwise1d_activation(sum, activation_type, act_param0, act_param1);
}

template<typename T, typename W>
__global__ void convolutiondepthwise1d_group_kernel(
    const T* input,
    T* output,
    const W* weight,
    const W* bias,
    size_t weight_channel_stride,
    int inw,
    int outw,
    int inch,
    int outch,
    int group,
    int kernel_w,
    int stride_w,
    int dilation_w,
    int pad_left,
    float pad_value,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc = blockIdx.y;
    if (ox >= outw || oc >= outch)
        return;

    const int inch_g = inch / group;
    const int outch_g = outch / group;
    const int g = oc / outch_g;

    const W* wptr = weight + (size_t)oc * weight_channel_stride;
    float sum = bias_term ? bias[oc] : 0.f;

    for (int q = 0; q < inch_g; q++)
    {
        const T* inptr = input + (size_t)(g * inch_g + q) * inw;
        for (int k = 0; k < kernel_w; k++)
        {
            const int ix = ox * stride_w + k * dilation_w - pad_left;
            sum += convolutiondepthwise1d_load_guarded(inptr, ix, inw, pad_value) * wptr[(size_t)q * kernel_w + k];
        }
    }

    output[(size_t)oc * outw + ox] = convolutiondepthwise1d_activation(sum, activation_type, act_param0, act_param1);
}

static void convolutiondepthwise1d_compute_output_width(
    int inw,
    int kernel_w,
    int dilation_w,
    int stride_w,
    int pad_left,
    int pad_right,
    int& outw,
    int& padded_w,
    int& effective_pad_left)
{
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;

    padded_w = inw;
    effective_pad_left = 0;

    if (pad_left > 0 || pad_right > 0)
    {
        padded_w = inw + pad_left + pad_right;
        effective_pad_left = pad_left;
    }
    else if (pad_left == -233 && pad_right == -233)
    {
        const int wpad = kernel_extent_w + (inw - 1) / stride_w * stride_w - inw;
        if (wpad > 0)
        {
            padded_w = inw + wpad;
            effective_pad_left = wpad / 2;
        }
    }
    else if (pad_left == -234 && pad_right == -234)
    {
        const int wpad = kernel_extent_w + (inw - 1) / stride_w * stride_w - inw;
        if (wpad > 0)
        {
            padded_w = inw + wpad;
            effective_pad_left = wpad - wpad / 2;
        }
    }

    outw = (padded_w - kernel_extent_w) / stride_w + 1;
}

template<typename T, typename W>
static int launch_convolutiondepthwise1d(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int num_output,
    int kernel_w,
    int stride_w,
    int dilation_w,
    int pad_left,
    int pad_right,
    float pad_value,
    int bias_term,
    int group,
    int activation_type,
    const Mat& activation_params,
    CudaMat& output_blob,
    CudaAllocator* allocator)
{
    if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
        return -100;
    if (input_blob.elemsize != sizeof(T) || weight_blob.elemsize != sizeof(W))
        return -100;
    if ((input_blob.dims != 1 && input_blob.dims != 2) || input_blob.w <= 0)
        return -100;
    if (num_output <= 0 || kernel_w <= 0 || stride_w <= 0 || dilation_w <= 0 || group <= 0)
        return -100;

    const int inw = input_blob.w;
    const int inch = input_blob.dims == 2 ? input_blob.h : 1;
    if (inch <= 0 || inch % group != 0 || num_output % group != 0)
        return -100;

    const int inch_g = inch / group;
    const size_t weight_channel_stride = weight_blob.dims == 3 ? weight_blob.cstep : (size_t)inch_g * kernel_w;
    if (weight_blob.dims == 3)
    {
        if (weight_blob.w != kernel_w || weight_blob.h != inch_g || weight_blob.c < num_output || weight_blob.cstep < (size_t)inch_g * kernel_w)
            return -100;
    }
    else if ((size_t)weight_blob.w < weight_channel_stride * num_output)
    {
        return -100;
    }
    if (bias_term && (bias_blob.elemsize != sizeof(W) || bias_blob.w < num_output))
        return -100;

    int outw = 0;
    int padded_w = 0;
    int effective_pad_left = 0;
    convolutiondepthwise1d_compute_output_width(
        inw, kernel_w, dilation_w, stride_w, pad_left, pad_right, outw, padded_w, effective_pad_left);
    if (outw <= 0 || padded_w <= 0)
        return -100;

    const bool reuse_top_blob = !output_blob.empty()
                                && output_blob.allocator == allocator
                                && output_blob.gpu_data != input_blob.gpu_data
                                && output_blob.elemsize == sizeof(T)
                                && output_blob.dims == 2
                                && output_blob.w == outw
                                && output_blob.h == num_output;
    if (!reuse_top_blob)
    {
        CudaMat output;
        output.create(outw, num_output, sizeof(T), allocator);
        if (output.empty())
            return -100;

        output_blob = output;
    }

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    const T* input_ptr = static_cast<const T*>(input_blob.gpu_data);
    T* output_ptr = static_cast<T*>(output_blob.gpu_data);
    const W* weight_ptr = static_cast<const W*>(weight_blob.gpu_data);
    const W* bias_ptr = bias_term ? static_cast<const W*>(bias_blob.gpu_data) : 0;

    const int threads_per_block = 256;
    const int x_blocks = (outw + threads_per_block - 1) / threads_per_block;
    const bool depthwise = inch == group && num_output == group;

    if (depthwise)
    {
        const dim3 blocks_per_grid(x_blocks, num_output);
        if (kernel_w == 3 && stride_w == 1 && dilation_w == 1 && effective_pad_left == 1)
        {
            convolutiondepthwise1d_depthwise_3x_kernel<<<blocks_per_grid, threads_per_block>>>(
                input_ptr, output_ptr, weight_ptr, bias_ptr, weight_channel_stride, inw, outw, pad_value, bias_term, activation_type, act_param0, act_param1);
        }
        else
        {
            convolutiondepthwise1d_depthwise_kernel<<<blocks_per_grid, threads_per_block>>>(
                input_ptr,
                output_ptr,
                weight_ptr,
                bias_ptr,
                weight_channel_stride,
                inw,
                outw,
                kernel_w,
                stride_w,
                dilation_w,
                effective_pad_left,
                pad_value,
                bias_term,
                activation_type,
                act_param0,
                act_param1);
        }
    }
    else
    {
        const dim3 blocks_per_grid(x_blocks, num_output);
        convolutiondepthwise1d_group_kernel<<<blocks_per_grid, threads_per_block>>>(
            input_ptr,
            output_ptr,
            weight_ptr,
            bias_ptr,
            weight_channel_stride,
            inw,
            outw,
            inch,
            num_output,
            group,
            kernel_w,
            stride_w,
            dilation_w,
            effective_pad_left,
            pad_value,
            bias_term,
            activation_type,
            act_param0,
            act_param1);
    }

    return convolutiondepthwise1d_check_launch();
}

int convolutiondepthwise1d_cuda(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int num_output,
    int kernel_w,
    int stride_w,
    int dilation_w,
    int pad_left,
    int pad_right,
    float pad_value,
    int bias_term,
    int group,
    int activation_type,
    const Mat& activation_params,
    CudaMat& output_blob,
    const Option& opt)
{
    if (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  unsupported input storage");
        return -1;
    }
    if (weight_blob.elemsize != 4u && weight_blob.elemsize != input_blob.elemsize)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  incompatible weight storage");
        return -1;
    }
    // Static models use FP32. Dynamic filters retain the input storage and channel stride.
    using FP16 = ConvolutionDepthWise1DStorage16<false>;
    using BF16 = ConvolutionDepthWise1DStorage16<true>;
    auto launch = launch_convolutiondepthwise1d<float, float>;
    if (input_blob.elemsize == 2u)
    {
        if (opt.use_bf16_storage)
            launch = weight_blob.elemsize == 4u ? launch_convolutiondepthwise1d<BF16, float> : launch_convolutiondepthwise1d<BF16, BF16>;
        else
            launch = weight_blob.elemsize == 4u ? launch_convolutiondepthwise1d<FP16, float> : launch_convolutiondepthwise1d<FP16, FP16>;
    }
    return launch(input_blob, weight_blob, bias_blob, num_output, kernel_w, stride_w, dilation_w,
                  pad_left, pad_right, pad_value, bias_term, group, activation_type, activation_params,
                  output_blob, opt.blob_cudaallocator);
}

} // namespace ncnn

#endif // NCNN_CUDA
