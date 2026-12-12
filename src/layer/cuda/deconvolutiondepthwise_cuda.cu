// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolutiondepthwise_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <climits>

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

template<typename T>
__device__ float product(T x, T y, bool)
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

template<typename T>
__global__ void deconvolutiondepthwise_pack_model16_kernel(const float* src, T* dst, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        dst[i] = encode<T>(src[i]);
}

static int pack_model_blob(const CudaMat& src, CudaMat& dst, bool bf16)
{
    if (!dst.empty()) return 0;
    CudaMat packed(src.w, (size_t)2u);
    if (src.empty() || packed.empty())
    {
        return deconvolutiondepthwise_cuda_error(-100, "packed model allocation");
    }
    const float* data = static_cast<const float*>(src.gpu_data);
    const int blocks = (src.w - 1) / 256 + 1;
    if (bf16)
        deconvolutiondepthwise_pack_model16_kernel<<<blocks, 256>>>(data, static_cast<BFloat16*>(packed.gpu_data), src.w);
    else
        deconvolutiondepthwise_pack_model16_kernel<<<blocks, 256>>>(data, static_cast<__half*>(packed.gpu_data), src.w);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        return deconvolutiondepthwise_cuda_error(-1, cudaGetErrorString(err));
    }
    dst = packed;
    return 0;
}

} // namespace

int DeconvolutionDepthWise_cuda::prepare_model16(bool bf16) const
{
    std::lock_guard<std::mutex> lock(weight_mutex);
    const int slot = bf16 ? 1 : 0;
    int ret = pack_model_blob(weight_blob, weight16[slot], bf16);
    if (ret || !bias_term) return ret;
    return pack_model_blob(bias_blob, bias16[slot], bf16);
}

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

struct DeconvolutionDepthWiseCudaShape
{
    int raw_w;
    int raw_h;
    int out_w;
    int out_h;
    int crop_left;
    int crop_top;
};

static int deconvolutiondepthwise_cuda_compute_shape(
    int w,
    int h,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int pad_left,
    int pad_right,
    int pad_top,
    int pad_bottom,
    int output_pad_right,
    int output_pad_bottom,
    int output_w,
    int output_h,
    DeconvolutionDepthWiseCudaShape& shape)
{
    if (w <= 0 || h <= 0 || kernel_w <= 0 || kernel_h <= 0 || dilation_w <= 0 || dilation_h <= 0 || stride_w <= 0 || stride_h <= 0)
        return -100;

    const long long kernel_extent_w = (long long)dilation_w * (kernel_w - 1) + 1;
    const long long kernel_extent_h = (long long)dilation_h * (kernel_h - 1) + 1;
    const long long raw_w = (long long)(w - 1) * stride_w + kernel_extent_w + output_pad_right;
    const long long raw_h = (long long)(h - 1) * stride_h + kernel_extent_h + output_pad_bottom;
    if (raw_w <= 0 || raw_h <= 0 || raw_w > INT_MAX || raw_h > INT_MAX)
        return -100;

    shape.raw_w = (int)raw_w;
    shape.raw_h = (int)raw_h;
    shape.out_w = shape.raw_w;
    shape.out_h = shape.raw_h;
    shape.crop_left = 0;
    shape.crop_top = 0;

    if (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0)
    {
        if (pad_left < 0 || pad_right < 0 || pad_top < 0 || pad_bottom < 0)
            return -100;

        shape.out_w = shape.raw_w - pad_left - pad_right;
        shape.out_h = shape.raw_h - pad_top - pad_bottom;
        shape.crop_left = pad_left;
        shape.crop_top = pad_top;
    }
    else if (output_w > 0 && output_h > 0)
    {
        const int wcut = shape.raw_w - output_w;
        const int hcut = shape.raw_h - output_h;
        if (wcut < 0 || hcut < 0)
            return -100;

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
        else
        {
            return -100;
        }
    }

    if (shape.out_w <= 0 || shape.out_h <= 0)
        return -100;
    if (shape.crop_left < 0 || shape.crop_top < 0 || shape.crop_left + shape.out_w > shape.raw_w || shape.crop_top + shape.out_h > shape.raw_h)
        return -100;

    return 0;
}

template<typename T>
__global__ void deconvolutiondepthwise_depthwise_kernel(
    const T* input,
    const T* weight,
    const T* bias,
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
    int bias_term,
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
    float sum = bias_term ? (float)bias[c] : 0.f;
    const T* inptr = input + (size_t)c * in_cstep;
    const T* kptr = weight + (size_t)c * weight_cstep;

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

template<typename T>
__global__ void deconvolutiondepthwise_group_kernel(
    const T* input,
    const T* weight,
    const T* bias,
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
    int bias_term,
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

    float sum = bias_term ? (float)bias[oc] : 0.f;
    const T* kptr = weight + (size_t)g * inch_g * weight_cstep + (size_t)p * maxk;

    for (int q = 0; q < inch_g; q++)
    {
        const T* inptr = input + (size_t)(g * inch_g + q) * in_cstep;
        const T* kptr_q = kptr + (size_t)q * weight_cstep;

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

// Two output channels share a six-row input strip. Traverse it backwards
// so each of the four output rows keeps the generic q, ky, kx order.
static __global__ void deconvolutiondepthwise_group_3x3s1_kernel(
    const float* __restrict__ input, const float* __restrict__ weight, const float* bias, float* output,
    size_t in_cstep, size_t out_cstep, size_t weight_cstep, int inw, int inh, int outw, int outh,
    int inch_g, int outch_g, int crop_left, int crop_top, int activation_type, float act_param0, float act_param1)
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
        const float initial = bias ? bias[oc + i] : 0.f;
#pragma unroll
        for (int r = 0; r < 4; r++)
            sums[i][r] = initial;
    }

    for (int q = 0; q < inch_g; q++)
    {
        const int ic = g * inch_g + q;
        const float* inptr = input + (size_t)ic * in_cstep;
        const float* kptr = weight + (size_t)ic * weight_cstep + (size_t)p * 9;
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

                const float v = inptr[(size_t)sy * inw + sx];
#pragma unroll
                for (int r = 0; r < 4; r++)
                {
                    const int ky = r - dy;
                    if ((unsigned int)ky < 3u)
                    {
                        sums[0][r] += v * kptr[ky * 3 + kx];
                        sums[1][r] += v * kptr[9 + ky * 3 + kx];
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 2; i++)
    {
        float* outptr = output + (size_t)(oc + i) * out_cstep + oy * outw + ox;
#pragma unroll
        for (int r = 0; r < 4; r++)
        {
            if (oy + r < outh)
                outptr[r * outw] = deconvolutiondepthwise_cuda_activation(sums[i][r], activation_type, act_param0, act_param1);
        }
    }
}

static int deconvolutiondepthwise_cuda_launch(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int outch,
    int kernel_w,
    int kernel_h,
    int dilation_w,
    int dilation_h,
    int stride_w,
    int stride_h,
    int pad_left,
    int pad_right,
    int pad_top,
    int pad_bottom,
    int output_pad_right,
    int output_pad_bottom,
    int output_w,
    int output_h,
    int group,
    size_t weight_cstep,
    int bias_term,
    int activation_type,
    float act_param0,
    float act_param1,
    CudaMat& output_blob, const Option& opt)
{
    if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
        return -100;
    const size_t bytes = input_blob.elemsize;
    if ((bytes != 4u && !(bytes == 2u && (opt.use_fp16_storage || opt.use_bf16_storage))) ||
        weight_blob.elemsize != bytes || (bias_term && bias_blob.elemsize != bytes))
        return -100;
    if ((input_blob.dims != 2 && input_blob.dims != 3) || input_blob.w <= 0 || input_blob.h <= 0)
        return -100;
    if (outch <= 0 || group <= 0 || outch % group != 0)
        return -100;

    const int inw = input_blob.w;
    const int inh = input_blob.h;
    const int inch = input_blob.dims == 3 ? input_blob.c : 1;
    if (inch <= 0 || inch % group != 0)
        return -100;

    DeconvolutionDepthWiseCudaShape shape;
    int ret = deconvolutiondepthwise_cuda_compute_shape(
                  inw,
                  inh,
                  kernel_w,
                  kernel_h,
                  dilation_w,
                  dilation_h,
                  stride_w,
                  stride_h,
                  pad_left,
                  pad_right,
                  pad_top,
                  pad_bottom,
                  output_pad_right,
                  output_pad_bottom,
                  output_w,
                  output_h,
                  shape);
    if (ret != 0)
        return ret;

    const bool reuse_top_blob = !output_blob.empty()
                                && output_blob.allocator == opt.blob_cudaallocator
                                && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1
                                && output_blob.gpu_data != input_blob.gpu_data
                                && output_blob.gpu_data != weight_blob.gpu_data
                                && output_blob.gpu_data != bias_blob.gpu_data
                                && output_blob.elemsize == bytes
                                && output_blob.w == shape.out_w
                                && output_blob.h == shape.out_h
                                && output_blob.c == outch
                                && output_blob.dims == 3;
    CudaMat new_output;
    CudaMat& output = reuse_top_blob ? output_blob : new_output;
    if (!reuse_top_blob)
    {
        output.create(shape.out_w, shape.out_h, outch, bytes, opt.blob_cudaallocator);
        if (output.empty())
            return deconvolutiondepthwise_cuda_error(-100, "output allocation failed");
    }

    const long long total = (long long)outch * shape.out_w * shape.out_h;
    if (total <= 0 || total > INT_MAX)
        return -100;

    auto dispatch = [&](auto type) {
        using T = decltype(type);
        const T* input_ptr = static_cast<const T*>(input_blob.gpu_data);
        const T* weight_ptr = static_cast<const T*>(weight_blob.gpu_data);
        const T* bias_ptr = bias_term ? static_cast<const T*>(bias_blob.gpu_data) : 0;
        T* output_ptr = static_cast<T*>(output.gpu_data);

        const int threads_per_block = 256;
        const int blocks_per_grid = ((int)total - 1) / threads_per_block + 1;
        if (inch == group && outch == group)
        {
            deconvolutiondepthwise_depthwise_kernel<<<blocks_per_grid, threads_per_block>>>(
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                input_blob.cstep,
                output.cstep,
                weight_cstep,
                inw,
                inh,
                shape.out_w,
                shape.out_h,
                group,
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
                act_param1, opt.use_fp16_arithmetic);
        }
        else
        {
            deconvolutiondepthwise_group_kernel<<<blocks_per_grid, threads_per_block>>>(
                input_ptr,
                weight_ptr,
                bias_ptr,
                output_ptr,
                input_blob.cstep,
                output.cstep,
                weight_cstep,
                inw,
                inh,
                shape.out_w,
                shape.out_h,
                inch,
                outch,
                group,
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
                act_param1, opt.use_fp16_arithmetic);
        }

    };
    // Channel pairs never straddle a group. Other layouts use the scalar kernel.
    if (bytes == 4u && kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1
        && dilation_w == 1 && dilation_h == 1 && (outch / group) % 2 == 0
        && outch / 2 <= 65535 && shape.out_h <= 65535 * 16)
    {
        const dim3 threads_per_block(32, 4);
        const dim3 blocks_per_grid((shape.out_w - 1) / 32 + 1, (shape.out_h - 1) / 16 + 1, outch / 2);
        deconvolutiondepthwise_group_3x3s1_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<float*>(output.gpu_data),
            input_blob.cstep, output.cstep, weight_cstep, inw, inh, shape.out_w, shape.out_h,
            inch / group, outch / group, shape.crop_left, shape.crop_top, activation_type, act_param0, act_param1);
    }
    else if (bytes == 4u)
        dispatch(float{});
    else if (opt.use_bf16_storage)
        dispatch(BFloat16{});
    else
        dispatch(__half{});

    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess)
    {
        return deconvolutiondepthwise_cuda_error(-1, cudaGetErrorString(error));
    }

    if (!reuse_top_blob)
        output_blob = output;

    return 0;
}

int DeconvolutionDepthWise_cuda::deconvolutiondepthwise_cuda(const CudaMat& input_blob, const CudaMat& weight_blob, const CudaMat& bias_blob, CudaMat& output_blob, const Option& opt) const
{
    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    return deconvolutiondepthwise_cuda_launch(
               input_blob,
               weight_blob,
               bias_blob,
               num_output,
               kernel_w,
               kernel_h,
               dilation_w,
               dilation_h,
               stride_w,
               stride_h,
               pad_left,
               pad_right,
               pad_top,
               pad_bottom,
               output_pad_right,
               output_pad_bottom,
               output_w,
               output_h,
               group,
               (size_t)(num_output / group) * kernel_w * kernel_h,
               bias_term,
               activation_type,
               act_param0,
               act_param1,
               output_blob, opt);
}

int DeconvolutionDepthWise_cuda::deconvolutiondepthwise_cuda_dynamic(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
{
    if (input_blobs.size() < 2 || (bias_term && input_blobs.size() < 3))
        return deconvolutiondepthwise_cuda_error(-100, "missing dynamic weights or bias");

    const CudaMat& input_blob = input_blobs[0];
    const CudaMat& dynamic_weight = input_blobs[1];
    CudaMat empty_bias;
    const CudaMat& dynamic_bias = bias_term ? input_blobs[2] : empty_bias;

    if (input_blob.empty() || (input_blob.dims != 2 && input_blob.dims != 3))
        return -100;
    if (dynamic_weight.dims != 4 || dynamic_weight.w <= 0 || dynamic_weight.h <= 0 || dynamic_weight.d <= 0 || dynamic_weight.c <= 0)
        return -100;
    if (dynamic_weight.elemsize != input_blob.elemsize)
        return -100;

    const int inch = input_blob.dims == 3 ? input_blob.c : 1;
    const int outch_g = dynamic_weight.d;
    if (inch <= 0 || group <= 0 || inch % group != 0 || dynamic_weight.c != inch)
        return -100;
    if (outch_g <= 0 || outch_g > INT_MAX / group)
        return -100;

    const int outch = outch_g * group;
    if (bias_term)
    {
        if (dynamic_bias.empty() || dynamic_bias.elemsize != input_blob.elemsize)
            return -100;

        size_t bias_count = (size_t)dynamic_bias.w;
        if (dynamic_bias.dims >= 2)
            bias_count *= dynamic_bias.h;
        if (dynamic_bias.dims >= 3)
            bias_count *= dynamic_bias.c;
        if (dynamic_bias.dims >= 4)
            bias_count *= dynamic_bias.d;
        if (bias_count != (size_t)outch)
            return -100;
    }

    output_blobs.resize(1);
    CudaMat& output_blob = output_blobs[0];

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    return deconvolutiondepthwise_cuda_launch(
               input_blob,
               dynamic_weight,
               dynamic_bias,
               outch,
               dynamic_weight.w,
               dynamic_weight.h,
               dilation_w,
               dilation_h,
               stride_w,
               stride_h,
               pad_left,
               pad_right,
               pad_top,
               pad_bottom,
               output_pad_right,
               output_pad_bottom,
               output_w,
               output_h,
               group,
               dynamic_weight.cstep,
               bias_term,
               activation_type,
               act_param0,
               act_param1,
               output_blob, opt);
}

} // namespace ncnn

#endif // NCNN_CUDA
