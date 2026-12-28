// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution1d_cuda.h"

#if NCNN_CUDA

#include "command.h"

#include <cuda_fp16.h>

#include <climits>
#include <cstdint>
#include <cublas_v2.h>
#include <cuda_runtime.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct Convolution1DStorage16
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

template<typename T>
__global__ void convolution1d_im2col_kernel(
    const T* input,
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

template<typename T>
__global__ void convolution1d_bias_activation_kernel(
    const float* product,
    T* output,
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
    float v = product[index];
    if (bias_term)
        v += bias[oc];

    output[index] = convolution1d_activation(v, activation_type, param0, param1);
}

struct Convolution1DWindow
{
    int inw;
    int outw;
    int inch;
    int outch;
    int weight_stride;
    int pad_left;
    float pad_value;
    int activation_type;
    float param0;
    float param1;
};

template<typename T>
struct alignas(4 * sizeof(T)) Convolution1DQuartet
{
    T data[4];
};

// A warp covers 32 output positions and four or eight filters. Its lanes
// reuse overlapping input windows for four neighboring positions.
// Divide the input channels among warps so that even short rows expose
// enough parallelism, then reduce in FP32 before applying the epilogue.
template<int Kernel, int Stride, bool Full, typename T, int Filters = 2>
static __global__ void convolution1d_window_kernel(
    const T* __restrict__ input, const float* __restrict__ weights, const float* bias, T* output,
    Convolution1DWindow g)
{
    constexpr int span = 3 * Stride + Kernel;
    const int warp = threadIdx.y;
    const int lane = threadIdx.x;
    const int x0 = blockIdx.x * 32;
    constexpr int channels = 4 * Filters;
    const int oc0 = blockIdx.y * channels;
    const int center = (x0 + (lane % 8) * 4) * Stride;
    const int oc = oc0 + lane / 8;
    float sum[Filters][4] = {};

#pragma unroll 2
    for (int q = warp; q < g.inch; q += 8)
    {
        float window[span];
        if constexpr (Full)
        {
            // A lane owns four outputs. The central one or two quartets
            // are complete and aligned. Only the halos may cross an edge.
            constexpr int left = Kernel / 2;
            constexpr int end = left + 4 * Stride;
            const T* src = input + (size_t)q * g.inw + center;
#pragma unroll
            for (int i = 0; i < left; i++)
                window[i] = center ? (float)src[i - left] : g.pad_value;
#pragma unroll
            for (int i = 0; i < Stride; i++)
            {
                const Convolution1DQuartet<T> v = *reinterpret_cast<const Convolution1DQuartet<T>*>(src + 4 * i);
#pragma unroll
                for (int j = 0; j < 4; j++)
                    window[left + 4 * i + j] = v.data[j];
            }
#pragma unroll
            for (int i = end; i < span; i++)
                window[i] = center + 4 * Stride < g.inw ? (float)src[i - left] : g.pad_value;
        }
        else
        {
#pragma unroll
            for (int i = 0; i < span; i++)
            {
                const int x = center - g.pad_left + i;
                window[i] = (unsigned)x < (unsigned)g.inw ? (float)input[(size_t)q * g.inw + x] : g.pad_value;
            }
        }
#pragma unroll
        for (int j = 0; j < Filters; j++)
        {
            const int p = oc + j * 4;
            if (Full || p < g.outch)
            {
#pragma unroll
                for (int k = 0; k < Kernel; k++)
                {
                    const float w = weights[p * g.weight_stride + q * Kernel + k];
#pragma unroll
                    for (int r = 0; r < 4; r++)
                        sum[j][r] = fmaf(window[r * Stride + k], w, sum[j][r]);
                }
            }
        }
    }

    // Consecutive float4 stores put the partial results in [warp][channel][x] order.
    __shared__ __align__(16) float partial[8][channels][32];
#pragma unroll
    for (int j = 0; j < Filters; j++)
    {
        float* dst = &partial[warp][j * 4 + lane / 8][lane % 8 * 4];
        *reinterpret_cast<float4*>(dst) = make_float4(sum[j][0], sum[j][1], sum[j][2], sum[j][3]);
    }
    __syncthreads();

    if (warp >= channels)
        return;
    const int p = oc0 + warp;
    const int x = x0 + lane;
    if (!Full && (p >= g.outch || x >= g.outw))
        return;
    float value = bias ? bias[p] : 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++)
        value += partial[i][warp][lane];
    output[p * g.outw + x] = convolution1d_activation(value, g.activation_type, g.param0, g.param1);
}

template<typename T, bool Full>
static auto convolution1d_select_window(int kernel_size, int stride)
{
    if (kernel_size == 1)
        return convolution1d_window_kernel<1, 1, Full, T>;
    if (kernel_size == 3)
        return stride == 1 ? convolution1d_window_kernel<3, 1, Full, T> : convolution1d_window_kernel<3, 2, Full, T>;
    if (kernel_size == 5)
        return convolution1d_window_kernel<5, 1, Full, T>;
    return convolution1d_window_kernel<7, 2, Full, T>;
}

// A dynamic 3-D filter has padding between output channels. Accumulate
// directly from its native storage without flattening the padding.
template<typename T, typename W>
__global__ void convolution1d_direct_kernel(const T* input, const W* weights, const W* bias, T* output,
                                             int total, int inw, int outw, int inch, size_t weight_stride,
                                             int bias_plane, size_t bias_stride, int kernel_w, int stride_w, int dilation_w, int pad_left, float pad_value,
                                             int activation_type, float param0, float param1)
{
    const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;
    const int oc = index / outw;
    const int start = (int)(index % outw) * stride_w - pad_left;
    const W* filter = weights + (size_t)oc * weight_stride;
    float sum = 0.f;
    if (bias)
    {
        const size_t i = bias_plane ? (oc / bias_plane) * bias_stride + oc % bias_plane : oc;
        sum = (float)bias[i];
    }
    for (int q = 0; q < inch; q++)
    {
        for (int k = 0; k < kernel_w; k++)
        {
            const int x = start + k * dilation_w;
            const float v = (unsigned)x < (unsigned)inw ? (float)input[(size_t)q * inw + x] : pad_value;
            sum += v * filter[(size_t)q * kernel_w + k];
        }
    }
    output[index] = convolution1d_activation(sum, activation_type, param0, param1);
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

template<typename T>
int Convolution1D_cuda::convolution1d_typed(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int output_channels,
    int kernel_size,
    CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
        return -100;
    if (weight_blob.elemsize != 4u && weight_blob.elemsize != sizeof(T))
        return -100;
    const size_t plane = (size_t)bias_blob.w * bias_blob.h * bias_blob.d;
    if (bias_term && (bias_blob.elemsize != weight_blob.elemsize || plane * bias_blob.c < (size_t)output_channels))
        return -100;
    // The CPU flattens dynamic bias by skipping each channel's padding.
    const int bias_plane = bias_term && plane < (size_t)output_channels && bias_blob.cstep != plane ? (int)plane : 0;
    if (input_blob.dims != 1 && input_blob.dims != 2)
        return -100;

    const int inw = input_blob.w;
    const int inch = input_blob.dims == 2 ? input_blob.h : 1;
    const int in_cstep = input_blob.dims == 2 ? inw : 1;

    if (kernel_size <= 0 || stride_w <= 0 || dilation_w <= 0 || inch > INT_MAX / kernel_size)
        return -100;

    int effective_pad_left = 0;
    const int outw = convolution1d_compute_output_width(inw, kernel_size, dilation_w, stride_w, pad_left, pad_right, effective_pad_left);
    if (outw <= 0 || inch <= 0 || output_channels <= 0)
        return -100;

    if (outw > INT_MAX / output_channels)
        return -100;
    const int K = inch * kernel_size;
    if (weight_blob.dims == 3 ? (weight_blob.w != kernel_size || weight_blob.h != inch || weight_blob.c < output_channels || weight_blob.cstep < (size_t)K)
                              : (size_t)weight_blob.w < (size_t)K * output_channels)
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  filter dimensions do not match input");
        return -100;
    }

    if (output_blob.empty() || output_blob.dims != 2 || output_blob.w != outw || output_blob.h != output_channels || output_blob.elemsize != sizeof(T) || output_blob.allocator != opt.blob_cudaallocator || output_blob.gpu_data == input_blob.gpu_data)
    {
        CudaMat output;
        output.create(outw, output_channels, sizeof(T), opt.blob_cudaallocator);
        if (output.empty())
            return -100;

        output_blob = output;
    }

    float param0 = 0.f;
    float param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        param1 = activation_params[1];

    const int total = outw * output_channels;
    const int weight_ld = weight_blob.dims == 3 ? (int)weight_blob.cstep : K;
    if (weight_blob.elemsize == 2u || bias_plane || (size_t)total * K <= 131072)
    {
        const int threads_per_block = 256;
        const int blocks_per_grid = (total - 1) / threads_per_block + 1;
        if (weight_blob.elemsize == 2u)
            convolution1d_direct_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<const T*>(weight_blob.gpu_data),
                bias_term ? static_cast<const T*>(bias_blob.gpu_data) : 0, static_cast<T*>(output_blob.gpu_data),
                total, inw, outw, inch, weight_ld, bias_plane, bias_blob.cstep, kernel_size, stride_w, dilation_w, effective_pad_left,
                pad_value, activation_type, param0, param1);
        else
            convolution1d_direct_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<const float*>(weight_blob.gpu_data),
                bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<T*>(output_blob.gpu_data),
                total, inw, outw, inch, weight_ld, bias_plane, bias_blob.cstep, kernel_size, stride_w, dilation_w, effective_pad_left,
                pad_value, activation_type, param0, param1);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Convolution1D forward failed  direct kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    // For compact convolutions, avoid materializing im2col and a separate
    // FP32 product. Leave long reductions and large matrices to cuBLAS.
    const bool unit_stride = stride_w == 1 && (kernel_size == 1 || kernel_size == 3 || kernel_size == 5);
    const bool downsample = stride_w == 2 && (kernel_size == 3 || kernel_size == 7);
    if (dilation_w == 1 && (unit_stride || downsample) && inch >= 8 && output_channels >= 8
        && output_channels <= 65535 * 8 && K <= 2048 && (size_t)total * K <= 64 * 1024 * 1024)
    {
        const dim3 threads_per_block(32, 8);
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        const float* weights = static_cast<const float*>(weight_blob.gpu_data);
        const float* bias = bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0;
        T* output = static_cast<T*>(output_blob.gpu_data);
        const Convolution1DWindow g = {inw, outw, inch, output_channels, weight_ld, effective_pad_left, pad_value,
                                       activation_type, param0, param1};
        // Full tiles align every row and lane offset. A shallow view can
        // retain the original allocator and refcount at a shifted address.
        const bool full = outw % 32 == 0 && output_channels % 8 == 0 &&
                          inw == outw * stride_w && effective_pad_left == kernel_size / 2 &&
                          reinterpret_cast<std::uintptr_t>(input) % alignof(Convolution1DQuartet<T>) == 0;
        // Long reductions with little spatial parallelism benefit from
        // smaller filter tiles. The eight input partitions and FP32 sum
        // order stay unchanged while twice as many blocks share the work.
        const bool split = full && total <= 32768 && K >= 768
                           && ((kernel_size == 3 && stride_w == 1) || kernel_size == 7);
        const dim3 blocks_per_grid((outw + 31) / 32, split ? output_channels / 4 : (output_channels + 7) / 8);
        auto kernel = full ? convolution1d_select_window<T, true>(kernel_size, stride_w)
                           : convolution1d_select_window<T, false>(kernel_size, stride_w);
        if (split)
            kernel = kernel_size == 3 ? convolution1d_window_kernel<3, 1, true, T, 1>
                                      : convolution1d_window_kernel<7, 2, true, T, 1>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, weights, bias, output, g);
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Convolution1D forward failed  window kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    // Keep cuBLAS and the epilogue in FP32. Narrow outputs need a product
    // buffer after the im2col rows until bias and activation have been applied.
    const int product_rows = sizeof(T) == 2u ? output_channels : 0;
    if (K > INT_MAX - product_rows)
        return -100;
    const int workspace_rows = K + product_rows;
    CudaAllocator* workspace_allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
    if (!workspace_allocator)
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  no stream workspace allocator");
        return -100;
    }
    CudaMat workspace_blob(outw, workspace_rows, sizeof(float), workspace_allocator);
    if (workspace_blob.empty())
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  GEMM workspace allocation failed");
        return -100;
    }

    const int col_tiles = (outw + 3) / 4;
    const dim3 im2col_grid((col_tiles + 127) / 128, K);
    convolution1d_im2col_kernel<<<im2col_grid, 128, 0, stream>>>(
        static_cast<const T*>(input_blob.gpu_data),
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

    const float alpha = 1.f;
    const float beta = 0.f;
    float* product = product_rows ? static_cast<float*>(workspace_blob.gpu_data) + (size_t)K * outw
                                  : static_cast<float*>(output_blob.gpu_data);
    cublasHandle_t handle = nullptr;
    const int handle_ret = cmd.get_cublas_handle(handle, CUBLAS_PEDANTIC_MATH);
    if (handle_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  get cuBLAS handle returned %d", handle_ret);
        return handle_ret;
    }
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
        product,
        outw);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        NCNN_LOGE("  *  CUDA Convolution1D forward failed  cuBLAS SGEMM status %d", (int)status);
        return -233;
    }

    convolution1d_bias_activation_kernel<<<(total - 1) / 256 + 1, 256, 0, stream>>>(
        product,
        static_cast<T*>(output_blob.gpu_data),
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

int Convolution1D_cuda::convolution1d_cuda(const CudaMat& input_blob, const CudaMat& weight_blob, const CudaMat& bias_blob,
            int output_channels, int kernel_size, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
{
    if (input_blob.elemsize == 4u)
        return convolution1d_typed<float>(input_blob, weight_blob, bias_blob, output_channels, kernel_size, output_blob, cmd, opt);
    if (input_blob.elemsize == 2u && opt.use_bf16_storage)
        return convolution1d_typed<Convolution1DStorage16<true>>(input_blob, weight_blob, bias_blob, output_channels, kernel_size, output_blob, cmd, opt);
    if (input_blob.elemsize == 2u && opt.use_fp16_storage && !opt.use_bf16_storage)
        return convolution1d_typed<Convolution1DStorage16<false>>(input_blob, weight_blob, bias_blob, output_channels, kernel_size, output_blob, cmd, opt);
    NCNN_LOGE("  *  CUDA Convolution1D forward failed  unsupported input storage");
    return -1;
}

} // namespace ncnn

#endif // NCNN_CUDA
