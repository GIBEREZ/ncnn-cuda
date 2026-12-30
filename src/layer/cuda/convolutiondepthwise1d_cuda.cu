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

template<int Kernel, typename T, typename W>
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

    const int taps = Kernel ? Kernel : kernel_w;
    const int start = ox * stride_w - pad_left;
#pragma unroll 4
    for (int k = 0; k < taps; k++)
    {
        const int ix = start + k * dilation_w;
        sum += convolutiondepthwise1d_load_guarded(inptr, ix, inw, pad_value) * kptr[k];
    }

    output[(size_t)channel * outw + ox] = convolutiondepthwise1d_activation(sum, activation_type, act_param0, act_param1);
}

// Each aligned quartet produces either four adjacent outputs or two stride-2
// outputs. Centered filters need the halo of one element on either side;
// a causal filter needs only the preceding quartet.
template<typename T, int N>
struct alignas(sizeof(T) * N) ConvolutionDepthWise1DVector
{
    T data[N];
};

template<int Kernel, int Stride, typename T, typename W>
static __global__ void convolutiondepthwise1d_columns_kernel(
    const T* input, T* output, const W* weight, const W* bias, size_t weight_channel_stride,
    int inw, float pad_value, int activation_type, float act_param0, float act_param1)
{
    const int x = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (x >= inw)
        return;

    const int channel = blockIdx.y;
    const size_t offset = (size_t)channel * inw + x;
    const T* src = input + offset;
    using Quartet = ConvolutionDepthWise1DVector<T, 4>;
    const Quartet values = *reinterpret_cast<const Quartet*>(src);
    constexpr int left = Kernel == 3 ? 1 : Kernel - 1;
    constexpr int count = 4 / Stride;
    float window[Kernel + (count - 1) * Stride];
    if constexpr (Kernel == 3)
    {
        window[0] = x ? (float)src[-1] : pad_value;
        if constexpr (Stride == 1)
            window[5] = x + 4 < inw ? (float)src[4] : pad_value;
    }
    else
    {
        Quartet prev = {};
        if (x)
            prev = *reinterpret_cast<const Quartet*>(src - 4);
#pragma unroll
        for (int i = 0; i < left; i++)
            window[i] = x ? (float)prev.data[4 - left + i] : pad_value;
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        window[left + i] = values.data[i];

    const W* filter = weight + (size_t)channel * weight_channel_stride;
    const float initial = bias ? (float)bias[channel] : 0.f;
    ConvolutionDepthWise1DVector<T, count> result;
#pragma unroll
    for (int i = 0; i < count; i++)
    {
        float sum = initial;
#pragma unroll
        for (int k = 0; k < Kernel; k++)
            sum += window[i * Stride + k] * filter[k];
        result.data[i] = convolutiondepthwise1d_activation(sum, activation_type, act_param0, act_param1);
    }
    reinterpret_cast<ConvolutionDepthWise1DVector<T, count>*>(output)[offset / 4] = result;
}

// Short grouped filters expose too few independent output warps when the
// channel reduction is long. Four groups of eight lanes share each window.
template<int K, typename T, typename W>
static __global__ void convolutiondepthwise1d_split_kernel(
    const T* input, T* output, const W* weight, const W* bias, size_t weight_channel_stride,
    int inw, int outw, int inch_g, int outch_g, int pad_left, float pad_value,
    int activation_type, float act_param0, float act_param1)
{
    const int x = blockIdx.x * 32 + (threadIdx.x / 32) * 8 + threadIdx.x % 8;
    const int split = threadIdx.x / 8 % 4;
    const int oc = blockIdx.y;
    const T* src = input + (size_t)(oc / outch_g) * inch_g * inw;
    const W* filter = weight + (size_t)oc * weight_channel_stride;
    float sum = 0.f;
    if (x < outw)
    {
#pragma unroll 2
        for (int q = split; q < inch_g; q += 4)
        {
#pragma unroll
            for (int k = 0; k < K; k++)
            {
                const float v = convolutiondepthwise1d_load_guarded(src + (size_t)q * inw, x - pad_left + k, inw, pad_value);
                sum += v * filter[(size_t)q * K + k];
            }
        }
    }

    // All lanes participate, including those beyond the last partial row.
    sum += __shfl_down_sync(0xffffffffu, sum, 16);
    sum += __shfl_down_sync(0xffffffffu, sum, 8);
    if (split == 0 && x < outw)
    {
        if (bias)
            sum += bias[oc];
        output[(size_t)oc * outw + x] = convolutiondepthwise1d_activation(sum, activation_type, act_param0, act_param1);
    }
}

// Sharing each sampled value across a pair of output channels cuts input
// traffic for large groups. Short rows keep one channel per block for occupancy.
template<int Kernel, int Channels, typename T, typename W>
static __global__ void convolutiondepthwise1d_group_columns_kernel(
    const T* input, T* output, const W* weight, const W* bias, size_t weight_channel_stride,
    int inw, int outw, int inch_g, int outch_g, int pad_left, float pad_value,
    int activation_type, float act_param0, float act_param1)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    if (ox >= outw)
        return;

    const int oc = blockIdx.y * Channels;
    const int group = oc / outch_g;
    const T* src = input + (size_t)group * inch_g * inw;
    const W* filter = weight + (size_t)oc * weight_channel_stride;
    float sums[Channels];
#pragma unroll
    for (int j = 0; j < Channels; j++)
        sums[j] = bias ? (float)bias[oc + j] : 0.f;

    const int start = ox - pad_left;
#pragma unroll 4
    for (int q = 0; q < inch_g; q++)
    {
#pragma unroll
        for (int k = 0; k < Kernel; k++)
        {
            const float v = convolutiondepthwise1d_load_guarded(src + (size_t)q * inw, start + k, inw, pad_value);
#pragma unroll
            for (int j = 0; j < Channels; j++)
                sums[j] += v * filter[(size_t)j * weight_channel_stride + q * Kernel + k];
        }
    }
#pragma unroll
    for (int j = 0; j < Channels; j++)
        output[(size_t)(oc + j) * outw + ox] = convolutiondepthwise1d_activation(sums[j], activation_type, act_param0, act_param1);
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
    CudaAllocator* allocator, cudaStream_t stream)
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

    const bool depthwise = inch == group && num_output == group;
    const int threads_per_block = outw <= 32 ? 32 : outw <= 128 ? 64 : 128;
    const int x_blocks = (outw - 1) / threads_per_block + 1;
    // Full rows must align every vector load and store. Odd widths, arbitrary
    // padding and dilation use per-element bounds checks below.
    const bool centered = kernel_w == 3 && effective_pad_left == 1 && stride_w <= 2;
    const bool causal = kernel_w == 5 && effective_pad_left == 4 && stride_w == 1;
    if (depthwise && dilation_w == 1 && (centered || causal) && inw >= 256 && inw % 4 == 0 && outw == inw / stride_w
        && input_blob.refcount && output_blob.refcount)
    {
        const dim3 blocks_per_grid((inw / 4 - 1) / threads_per_block + 1, num_output);
        auto kernel = stride_w == 2 ? convolutiondepthwise1d_columns_kernel<3, 2, T, W>
                      : kernel_w == 3 ? convolutiondepthwise1d_columns_kernel<3, 1, T, W>
                                      : convolutiondepthwise1d_columns_kernel<5, 1, T, W>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input_ptr, output_ptr, weight_ptr, bias_ptr, weight_channel_stride,
                                                       inw, pad_value, activation_type, act_param0, act_param1);
    }
    else if (depthwise)
    {
        const dim3 blocks_per_grid(x_blocks, num_output);
        auto kernel = kernel_w == 3 ? convolutiondepthwise1d_depthwise_kernel<3, T, W>
                      : kernel_w == 5 ? convolutiondepthwise1d_depthwise_kernel<5, T, W>
                                      : convolutiondepthwise1d_depthwise_kernel<0, T, W>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input_ptr, output_ptr, weight_ptr, bias_ptr, weight_channel_stride,
                                                       inw, outw, kernel_w, stride_w, dilation_w, effective_pad_left,
                                                       pad_value, bias_term, activation_type, act_param0, act_param1);
    }
    else if (stride_w == 1 && dilation_w == 1 && (kernel_w == 3 || kernel_w == 5)
             && inch_g >= 16 && outw >= 8 && (size_t)outw * num_output < 16384)
    {
        const dim3 blocks_per_grid((outw - 1) / 32 + 1, num_output);
        auto kernel = kernel_w == 3 ? convolutiondepthwise1d_split_kernel<3, T, W>
                                    : convolutiondepthwise1d_split_kernel<5, T, W>;
        kernel<<<blocks_per_grid, 128, 0, stream>>>(input_ptr, output_ptr, weight_ptr, bias_ptr, weight_channel_stride,
                                                    inw, outw, inch_g, num_output / group, effective_pad_left, pad_value,
                                                    activation_type, act_param0, act_param1);
    }
    else if (stride_w == 1 && dilation_w == 1 && (kernel_w == 1 || kernel_w == 3 || kernel_w == 5))
    {
        const int outch_g = num_output / group;
        const bool pair = outch_g % 2 == 0 && (size_t)outw * num_output >= 16384;
        const dim3 blocks_per_grid(x_blocks, num_output / (pair ? 2 : 1));
        auto kernel = kernel_w == 1 ? convolutiondepthwise1d_group_columns_kernel<1, 1, T, W>
                      : kernel_w == 3 ? convolutiondepthwise1d_group_columns_kernel<3, 1, T, W>
                                      : convolutiondepthwise1d_group_columns_kernel<5, 1, T, W>;
        if (pair)
            kernel = kernel_w == 1 ? convolutiondepthwise1d_group_columns_kernel<1, 2, T, W>
                     : kernel_w == 3 ? convolutiondepthwise1d_group_columns_kernel<3, 2, T, W>
                                     : convolutiondepthwise1d_group_columns_kernel<5, 2, T, W>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input_ptr, output_ptr, weight_ptr, bias_ptr, weight_channel_stride,
                                                       inw, outw, inch_g, outch_g, effective_pad_left, pad_value,
                                                       activation_type, act_param0, act_param1);
    }
    else
    {
        const dim3 blocks_per_grid(x_blocks, num_output);
        convolutiondepthwise1d_group_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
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
    CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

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
                  output_blob, opt.blob_cudaallocator, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
