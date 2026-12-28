// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolutiondepthwise_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

namespace {

// NCNN scalar BF16 rounds halfway values away from zero.
struct BFloat16
{
    unsigned short bits;
    __device__ operator float() const { return __uint_as_float((unsigned int)bits << 16); }
};

template<typename T>
__device__ T encode(float x)
{
    return static_cast<T>(x);
}

// Match the pack1 scalar CPU conversion, including halfway values and underflow.
template<>
__device__ __half encode(float x)
{
    const unsigned int bits = __float_as_uint(x);
    const unsigned int sign = (bits >> 16) & 0x8000u;
    const unsigned int exponent = (bits >> 23) & 255u;
    const unsigned int mantissa = bits & 0x7fffffu;
    if (exponent < 113u) return __ushort_as_half(sign);
    if (exponent >= 143u)
        return __ushort_as_half(sign | (exponent == 255u && mantissa ? 0x7e00u : 0x7c00u));
    return __ushort_as_half(sign | (((exponent - 112u) << 10) + ((mantissa + 0x1000u) >> 13)));
}

template<>
__device__ BFloat16 encode(float x)
{
    return BFloat16{(unsigned short)((__float_as_uint(x) + 0x8000u) >> 16)};
}

template<typename T, typename W>
__device__ float product(T x, W y, bool)
{
    return (float)x * (float)y;
}

template<>
__device__ float product(__half x, __half y, bool half_arithmetic)
{
#if __CUDA_ARCH__ >= 530
    if (half_arithmetic)
        return __half2float(__hmul(x, y));
#endif
    return __half2float(x) * __half2float(y);
}

// An implicit FP32 pipeline may receive an explicitly typed FP16 input.
template<>
__device__ float product(__half x, float y, bool half_arithmetic)
{
    return product(x, encode<__half>(y), half_arithmetic);
}

template<>
__device__ float product(BFloat16 x, float y, bool)
{
    return (float)x * (float)encode<BFloat16>(y);
}

template<typename T, typename W>
struct Bias
{
    const W* data;
    int plane;
    size_t cstep;

    __device__ float operator()(int oc) const
    {
        if (!data)
            return 0.f;
        // Dynamic biases are flattened in channel order, excluding padding.
        const size_t index = plane ? (size_t)(oc / plane) * cstep + oc % plane : (size_t)oc;
        const float value = (float)data[index];
        // Match the filter conversion when a default FP32 pipeline receives 16-bit activations.
        return sizeof(T) < sizeof(W) ? (float)encode<T>(value) : value;
    }
};

static __device__ __forceinline__ float deconvolutiondepthwise_cuda_activation(float v, int activation_type, float param0, float param1)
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
struct alignas(2 * sizeof(T)) OutputPair
{
    T x;
    T y;
};

// Two adjacent outputs use the even and odd taps of one filter. In ascending
// tap order, their input indices descend through the same six or seven samples.
template<typename T, typename W>
__global__ void deconvolutiondepthwise_12x1s2_kernel(
    const T* __restrict__ input, const W* __restrict__ weight, Bias<T, W> bias, T* output,
    size_t in_cstep, size_t out_cstep, size_t weight_cstep, int inw, int inh, int outw,
    int crop_left, int crop_top, int activation_type, float act_param0, float act_param1, bool half_arithmetic)
{
    const int ox = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (ox >= outw)
        return;

    const int oy = blockIdx.y;
    const int c = blockIdx.z;
    const int sy = oy + crop_top;
    float sum0 = bias(c);
    float sum1 = sum0;
    if (sy < inh)
    {
        const T* inptr = input + (size_t)c * in_cstep + (size_t)sy * inw;
        const W* kptr = weight + (size_t)c * weight_cstep;
        const int sx0 = (ox + crop_left) >> 1;
        const int phase = crop_left & 1;

        // An odd crop shifts the second output's tap zero one input to the right.
        if (phase && sx0 + 1 < inw)
            sum1 += product(inptr[sx0 + 1], kptr[0], half_arithmetic);

#pragma unroll
        for (int i = 0; i < 6; i++)
        {
            const int sx = sx0 - i;
            if ((unsigned int)sx >= (unsigned int)inw)
                continue;

            const T v = inptr[sx];
            const int kx = 2 * i + phase;
            sum0 += product(v, kptr[kx], half_arithmetic);
            if (kx + 1 < 12)
                sum1 += product(v, kptr[kx + 1], half_arithmetic);
        }
    }

    T* outptr = output + (size_t)c * out_cstep + (size_t)oy * outw + ox;
    const T first = encode<T>(deconvolutiondepthwise_cuda_activation(sum0, activation_type, act_param0, act_param1));
    if (ox + 1 == outw)
    {
        outptr[0] = first;
        return;
    }

    const T second = encode<T>(deconvolutiondepthwise_cuda_activation(sum1, activation_type, act_param0, act_param1));
    // The view offset, channel pitch and row width all affect pair alignment.
    if (reinterpret_cast<size_t>(outptr) % alignof(OutputPair<T>) == 0)
        *reinterpret_cast<OutputPair<T>*>(outptr) = OutputPair<T>{first, second};
    else
    {
        outptr[0] = first;
        outptr[1] = second;
    }
}

template<typename T, typename W>
__global__ void deconvolutiondepthwise_depthwise_kernel(
    const T* input,
    const W* weight,
    Bias<T, W> bias,
    T* output,
    size_t in_cstep,
    size_t out_cstep,
    size_t weight_cstep,
    int inw,
    int inh,
    int outw,
    int outh,
    int channels,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int crop_left,
    int crop_top,
    int activation_type,
    float act_param0,
    float act_param1, bool half_arithmetic)
{
    const int spatial_size = outw * outh;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= channels * spatial_size)
        return;

    const int c = index / spatial_size;
    const int spatial = index - c * spatial_size;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;
    const int raw_y = oy + crop_top;
    const int raw_x = ox + crop_left;
    float sum = bias(c);
    const T* inptr = input + (size_t)c * in_cstep;
    const W* kptr = weight + (size_t)c * weight_cstep;

    for (int ky = 0; ky < kernel_h; ky++)
    {
        const int sy_dilated = raw_y - ky * dilation_h;
        if (sy_dilated < 0)
            break;
        if (sy_dilated % stride_h != 0)
            continue;

        const int sy = sy_dilated / stride_h;
        if (sy >= inh)
            continue;

        for (int kx = 0; kx < kernel_w; kx++)
        {
            const int sx_dilated = raw_x - kx * dilation_w;
            if (sx_dilated < 0)
                break;
            if (sx_dilated % stride_w != 0)
                continue;

            const int sx = sx_dilated / stride_w;
            if (sx >= inw)
                continue;

            sum += product(inptr[(size_t)sy * inw + sx], kptr[ky * kernel_w + kx], half_arithmetic);
        }
    }

    output[(size_t)c * out_cstep + spatial] = encode<T>(deconvolutiondepthwise_cuda_activation(sum, activation_type, act_param0, act_param1));
}

template<typename T, typename W>
__global__ void deconvolutiondepthwise_group_kernel(
    const T* input,
    const W* weight,
    Bias<T, W> bias,
    T* output,
    size_t in_cstep,
    size_t out_cstep,
    size_t weight_cstep,
    int inw,
    int inh,
    int outw,
    int outh,
    int inch,
    int outch,
    int group,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int crop_left,
    int crop_top,
    int activation_type,
    float act_param0,
    float act_param1, bool half_arithmetic)
{
    const int spatial_size = outw * outh;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= outch * spatial_size)
        return;

    const int oc = index / spatial_size;
    const int spatial = index - oc * spatial_size;
    const int oy = spatial / outw;
    const int ox = spatial - oy * outw;
    const int raw_y = oy + crop_top;
    const int raw_x = ox + crop_left;
    const int inch_g = inch / group;
    const int outch_g = outch / group;
    const int g = oc / outch_g;
    const int p = oc - g * outch_g;
    const int maxk = kernel_w * kernel_h;

    float sum = bias(oc);
    const W* kptr = weight + (size_t)g * inch_g * weight_cstep + (size_t)p * maxk;

    for (int q = 0; q < inch_g; q++)
    {
        const T* inptr = input + (size_t)(g * inch_g + q) * in_cstep;
        const W* kptr_q = kptr + (size_t)q * weight_cstep;

        for (int ky = 0; ky < kernel_h; ky++)
        {
            const int sy_dilated = raw_y - ky * dilation_h;
            if (sy_dilated < 0)
                break;
            if (sy_dilated % stride_h != 0)
                continue;

            const int sy = sy_dilated / stride_h;
            if (sy >= inh)
                continue;

            for (int kx = 0; kx < kernel_w; kx++)
            {
                const int sx_dilated = raw_x - kx * dilation_w;
                if (sx_dilated < 0)
                    break;
                if (sx_dilated % stride_w != 0)
                    continue;

                const int sx = sx_dilated / stride_w;
                if (sx >= inw)
                    continue;

                sum += product(inptr[(size_t)sy * inw + sx], kptr_q[ky * kernel_w + kx], half_arithmetic);
            }
        }
    }

    output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolutiondepthwise_cuda_activation(sum, activation_type, act_param0, act_param1));
}

// Align each 2x2 tile to the uncropped stride phases. All four outputs
// draw from the same 2x2 input neighborhood, even with an odd crop.
template<int K, typename T, typename W>
__global__ void deconvolutiondepthwise_stride2_kernel(
    const T* __restrict__ input, const W* __restrict__ weight, Bias<T, W> bias, T* output,
    size_t in_cstep, size_t out_cstep, size_t weight_cstep, int inw, int inh, int outw, int outh,
    int crop_left, int crop_top, int activation_type, float act_param0, float act_param1, bool half_arithmetic)
{
    const int tx = blockIdx.x * blockDim.x + threadIdx.x;
    const int ty = blockIdx.y * blockDim.y + threadIdx.y;
    if (tx > (outw - 1 + (crop_left & 1)) / 2 || ty > (outh - 1 + (crop_top & 1)) / 2)
        return;

    const int c = blockIdx.z;
    const int ox = tx * 2 - (crop_left & 1);
    const int oy = ty * 2 - (crop_top & 1);
    const T* inptr = input + (size_t)c * in_cstep;
    const W* kptr = weight + (size_t)c * weight_cstep;
    const float b = bias(c);
    float sums[2][2] = {{b, b}, {b, b}};

#pragma unroll
    for (int j = 0; j < 2; j++)
    {
        const int sy = ty + crop_top / 2 - j;
        if ((unsigned)sy >= (unsigned)inh)
            continue;
#pragma unroll
        for (int i = 0; i < 2; i++)
        {
            const int sx = tx + crop_left / 2 - i;
            if ((unsigned)sx >= (unsigned)inw)
                continue;
            const T v = inptr[(size_t)sy * inw + sx];
#pragma unroll
            for (int y = 0; y < 2; y++)
            {
#pragma unroll
                for (int x = 0; x < 2; x++)
                {
                    const int ky = j * 2 + y;
                    const int kx = i * 2 + x;
                    if (ky < K && kx < K)
                        sums[y][x] += product(v, kptr[ky * K + kx], half_arithmetic);
                }
            }
        }
    }

#pragma unroll
    for (int y = 0; y < 2; y++)
    {
        if ((unsigned)(oy + y) >= (unsigned)outh)
            continue;
        T* row = output + (size_t)c * out_cstep + (size_t)(oy + y) * outw;
#pragma unroll
        for (int x = 0; x < 2; x++)
            if ((unsigned)(ox + x) < (unsigned)outw)
                row[ox + x] = encode<T>(deconvolutiondepthwise_cuda_activation(sums[y][x], activation_type, act_param0, act_param1));
    }
}

// Each of four warps stages one input plane and its eight filters. The
// block then produces 16x4 outputs for eight channels within one group.
// Keep the q, ky, kx order of the direct kernel for every accumulator.
template<typename T>
__global__ void deconvolutiondepthwise_group_3x3s1_tiled_kernel(
    const T* __restrict__ input, const T* __restrict__ weight, Bias<T, T> bias, T* output,
    size_t in_cstep, size_t out_cstep, size_t weight_cstep, int inw, int inh, int outw, int outh,
    int inch_g, int outch_g, int crop_left, int crop_top, int activation_type, float act_param0, float act_param1)
{
    __shared__ float pixels[4][6 * 18];
    __shared__ float filters[4][8 * 9];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int x = threadIdx.x % 16;
    const int p = threadIdx.x / 16;
    const int oc0 = blockIdx.z * 8;
    const int g = oc0 / outch_g;
    const int ox = blockIdx.x * 16 + x;
    const int oy = blockIdx.y * 4;
    const float initial = bias(oc0 + p);
    float sums[4] = {initial, initial, initial, initial};

    for (int base = 0; base < inch_g; base += 4)
    {
        const int ic = g * inch_g + base + warp;
        const T* inptr = input + (size_t)ic * in_cstep;
        const T* kptr = weight + (size_t)ic * weight_cstep + (size_t)(oc0 - g * outch_g) * 9;
#pragma unroll
        for (int i = lane; i < 8 * 9; i += 32)
            filters[warp][i] = (float)kptr[i];
#pragma unroll
        for (int i = lane; i < 6 * 18; i += 32)
        {
            const unsigned int sy = blockIdx.y * 4 + crop_top + i / 18 - 2;
            const unsigned int sx = blockIdx.x * 16 + crop_left + i % 18 - 2;
            pixels[warp][i] = sy < (unsigned)inh && sx < (unsigned)inw ? (float)inptr[(size_t)sy * inw + sx] : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int q = 0; q < 4; q++)
        {
#pragma unroll
            for (int k = 0; k < 9; k++)
            {
                const float coeff = filters[q][p * 9 + k];
#pragma unroll
                for (int r = 0; r < 4; r++)
                    sums[r] += pixels[q][(r + 2 - k / 3) * 18 + x + 2 - k % 3] * coeff;
            }
        }
        __syncthreads();
    }

    if (ox >= outw)
        return;

    T* outptr = output + (size_t)(oc0 + p) * out_cstep + (size_t)oy * outw + ox;
#pragma unroll
    for (int r = 0; r < 4; r++)
        if (oy + r < outh)
            outptr[r * outw] = encode<T>(deconvolutiondepthwise_cuda_activation(sums[r], activation_type, act_param0, act_param1));
}

// Two output channels share a six-row input strip. Traverse it backwards
// so each of the four output rows keeps the generic q, ky, kx order.
template<typename T, typename W>
__global__ void deconvolutiondepthwise_group_3x3s1_kernel(
    const T* __restrict__ input, const W* __restrict__ weight, Bias<T, W> bias, T* output,
    size_t in_cstep, size_t out_cstep, size_t weight_cstep, int inw, int inh, int outw, int outh,
    int inch_g, int outch_g, int crop_left, int crop_top, int activation_type, float act_param0, float act_param1, bool half_arithmetic)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = (blockIdx.y * blockDim.y + threadIdx.y) * 4;
    if (ox >= outw || oy >= outh)
        return;

    const int oc = blockIdx.z * 2;
    const int g = oc / outch_g;
    const int p = oc - g * outch_g;
    const int raw_x = ox + crop_left;
    const int raw_y = oy + crop_top;

    float sums[2][4];
#pragma unroll
    for (int i = 0; i < 2; i++)
    {
        const float initial = bias(oc + i);
#pragma unroll
        for (int r = 0; r < 4; r++)
            sums[i][r] = initial;
    }

    for (int q = 0; q < inch_g; q++)
    {
        const int ic = g * inch_g + q;
        const T* inptr = input + (size_t)ic * in_cstep;
        const W* kptr = weight + (size_t)ic * weight_cstep + (size_t)p * 9;
#pragma unroll
        for (int dy = 3; dy >= -2; dy--)
        {
            const unsigned int sy = (unsigned int)raw_y + dy;
            if (sy >= (unsigned int)inh)
                continue;

#pragma unroll
            for (int kx = 0; kx < 3; kx++)
            {
                const int sx = raw_x - kx;
                if ((unsigned int)sx >= (unsigned int)inw)
                    continue;

                const T v = inptr[(size_t)sy * inw + sx];
#pragma unroll
                for (int r = 0; r < 4; r++)
                {
                    const int ky = r - dy;
                    if ((unsigned int)ky < 3u)
                    {
                        sums[0][r] += product(v, kptr[ky * 3 + kx], half_arithmetic);
                        sums[1][r] += product(v, kptr[9 + ky * 3 + kx], half_arithmetic);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; i++)
    {
        T* outptr = output + (size_t)(oc + i) * out_cstep + oy * outw + ox;
#pragma unroll
        for (int r = 0; r < 4; r++)
        {
            if (oy + r < outh)
                outptr[r * outw] = encode<T>(deconvolutiondepthwise_cuda_activation(sums[i][r], activation_type, act_param0, act_param1));
        }
    }
}

} // namespace

int deconvolutiondepthwise_cuda(const DeconvolutionDepthWise& layer, const CudaMat& input_blob, const CudaMat& weight_blob,
                                const CudaMat& bias_blob, CudaMat& output_blob, int crop_left, int crop_top, bool weight_bf16, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    const int inch = input_blob.dims == 3 ? input_blob.c : 1;
    const int outch = output_blob.c;
    const int group = layer.group;
    const int kernel_w = layer.dynamic_weight ? weight_blob.w : layer.kernel_w;
    const int kernel_h = layer.dynamic_weight ? weight_blob.h : layer.kernel_h;
    const size_t weight_cstep = layer.dynamic_weight ? weight_blob.cstep : (size_t)(outch / group) * kernel_w * kernel_h;
    const float act_param0 = layer.activation_params.w >= 1 ? layer.activation_params[0] : 0.f;
    const float act_param1 = layer.activation_params.w >= 2 ? layer.activation_params[1] : 0.f;
    const int bias_plane = bias_blob.c > 1 ? bias_blob.w * bias_blob.h * bias_blob.d : 0;

    auto dispatch = [&](auto activation, auto filter) {
        using T = decltype(activation);
        using W = decltype(filter);
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        const W* weights = static_cast<const W*>(weight_blob.gpu_data);
        const Bias<T, W> bias = {static_cast<const W*>(bias_blob.gpu_data), bias_plane, bias_blob.cstep};
        T* output = static_cast<T*>(output_blob.gpu_data);

        if (inch == group && outch == group && kernel_w == 12 && kernel_h == 1
            && layer.stride_w == 2 && layer.stride_h == 1 && layer.dilation_w == 1
            && output_blob.h <= 65535 && outch <= 65535)
        {
            const int threads_per_block = 128;
            const dim3 blocks_per_grid((output_blob.w - 1) / (2 * threads_per_block) + 1, output_blob.h, outch);
            deconvolutiondepthwise_12x1s2_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, weights, bias, output, input_blob.cstep, output_blob.cstep, weight_cstep,
                input_blob.w, input_blob.h, output_blob.w, crop_left, crop_top,
                layer.activation_type, act_param0, act_param1, opt.use_fp16_arithmetic);
            return;
        }

        if (inch == group && outch == group && kernel_w == kernel_h && (kernel_w == 3 || kernel_w == 4)
            && layer.stride_w == 2 && layer.stride_h == 2 && layer.dilation_w == 1 && layer.dilation_h == 1
            && output_blob.h - 1 + (crop_top & 1) < 65535 * 8 && outch <= 65535)
        {
            const dim3 threads_per_block(32, 4);
            const dim3 blocks_per_grid((output_blob.w - 1 + (crop_left & 1)) / 64 + 1,
                                       (output_blob.h - 1 + (crop_top & 1)) / 8 + 1, outch);
            if (kernel_w == 3)
                deconvolutiondepthwise_stride2_kernel<3><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    input, weights, bias, output, input_blob.cstep, output_blob.cstep, weight_cstep,
                    input_blob.w, input_blob.h, output_blob.w, output_blob.h, crop_left, crop_top,
                    layer.activation_type, act_param0, act_param1, opt.use_fp16_arithmetic);
            else
                deconvolutiondepthwise_stride2_kernel<4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    input, weights, bias, output, input_blob.cstep, output_blob.cstep, weight_cstep,
                    input_blob.w, input_blob.h, output_blob.w, output_blob.h, crop_left, crop_top,
                    layer.activation_type, act_param0, act_param1, opt.use_fp16_arithmetic);
            return;
        }

        // Shared tiles widen operands to FP32. Keep mixed storage and FP16
        // multiplication on the direct path, which implements their conversions.
        if constexpr (std::is_same<T, W>::value)
        {
            if (kernel_w == 3 && kernel_h == 3 && layer.stride_w == 1 && layer.stride_h == 1
                && layer.dilation_w == 1 && layer.dilation_h == 1 && !(std::is_same<T, __half>::value && opt.use_fp16_arithmetic)
                && (inch / group) % 4 == 0 && (outch / group) % 8 == 0 && outch / 8 <= 65535
                && output_blob.w >= 16 && output_blob.h >= 4 && output_blob.h <= 65535 * 4)
            {
                const int threads_per_block = 128;
                const dim3 blocks_per_grid((output_blob.w - 1) / 16 + 1, (output_blob.h - 1) / 4 + 1, outch / 8);
                deconvolutiondepthwise_group_3x3s1_tiled_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    input, weights, bias, output, input_blob.cstep, output_blob.cstep, weight_cstep,
                    input_blob.w, input_blob.h, output_blob.w, output_blob.h, inch / group, outch / group,
                    crop_left, crop_top, layer.activation_type, act_param0, act_param1);
                return;
            }
        }

        // Channel pairs must never straddle a group.
        if (kernel_w == 3 && kernel_h == 3 && layer.stride_w == 1 && layer.stride_h == 1
            && layer.dilation_w == 1 && layer.dilation_h == 1 && (outch / group) % 2 == 0
            && outch / 2 <= 65535 && output_blob.h <= 65535 * 16)
        {
            const dim3 threads_per_block(32, 4);
            const dim3 blocks_per_grid((output_blob.w - 1) / 32 + 1, (output_blob.h - 1) / 16 + 1, outch / 2);
            deconvolutiondepthwise_group_3x3s1_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, weights, bias, output, input_blob.cstep, output_blob.cstep, weight_cstep,
                input_blob.w, input_blob.h, output_blob.w, output_blob.h, inch / group, outch / group,
                crop_left, crop_top, layer.activation_type, act_param0, act_param1, opt.use_fp16_arithmetic);
            return;
        }

        const int threads_per_block = 256;
        const int blocks_per_grid = (output_blob.w * output_blob.h * outch - 1) / threads_per_block + 1;
        if (inch == group && outch == group)
        {
            deconvolutiondepthwise_depthwise_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, weights, bias, output, input_blob.cstep, output_blob.cstep, weight_cstep,
                input_blob.w, input_blob.h, output_blob.w, output_blob.h, group, kernel_w, kernel_h,
                layer.dilation_w, layer.dilation_h, layer.stride_w, layer.stride_h,
                crop_left, crop_top, layer.activation_type, act_param0, act_param1, opt.use_fp16_arithmetic);
        }
        else
        {
            deconvolutiondepthwise_group_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, weights, bias, output, input_blob.cstep, output_blob.cstep, weight_cstep,
                input_blob.w, input_blob.h, output_blob.w, output_blob.h, inch, outch, group, kernel_w, kernel_h,
                layer.dilation_w, layer.dilation_h, layer.stride_w, layer.stride_h,
                crop_left, crop_top, layer.activation_type, act_param0, act_param1, opt.use_fp16_arithmetic);
        }
    };

    if (weight_blob.elemsize == input_blob.elemsize)
    {
        if (input_blob.elemsize == 4u)
            dispatch(float{}, float{});
        else if (opt.use_bf16_storage)
            dispatch(BFloat16{}, BFloat16{});
        else
            dispatch(__half{}, __half{});
    }
    else if (input_blob.elemsize == 4u)
    {
        if (weight_bf16)
            dispatch(float{}, BFloat16{});
        else
            dispatch(float{}, __half{});
    }
    else if (opt.use_bf16_storage)
        dispatch(BFloat16{}, float{});
    else
        dispatch(__half{}, float{});

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward failed  kernel launch failed  %s", cudaGetErrorString(error));
        return -1;
    }
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
