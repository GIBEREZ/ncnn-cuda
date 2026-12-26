// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution_cuda.h"

#if NCNN_CUDA

#include <cublas_v2.h>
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

// Mixed calls must preserve the model's narrow storage semantics without
// allocating another filter. FP16 model weights can include subnormals.
template<typename T>
__device__ T encode_weight(float value)
{
    return encode<T>(value);
}

template<>
__device__ __half encode_weight(float value)
{
    const float magnitude = fabsf(value);
    if (magnitude > 0.f && magnitude < 1.f / 16384.f)
        return __ushort_as_half((value < 0.f ? 0x8000u : 0u) | (unsigned short)(magnitude * 16777216.f + 0.5f));
    return encode<__half>(value);
}

template<>
__device__ float product(__half x, float y, bool half_arithmetic)
{
    return product(x, encode_weight<__half>(y), half_arithmetic);
}

template<>
__device__ float product(BFloat16 x, float y, bool)
{
    return (float)x * (float)encode<BFloat16>(y);
}

} // namespace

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

// A small channel reduction fits in one thread. Fusing the dot product with
// the border checks avoids staging a GEMM workspace for these small images.
template<typename T>
static __global__ void deconvolution_direct3x3_kernel(const T* input, const T* weights, const T* bias,
                                                T* output, int w, int h, int inch, size_t in_step, int outw,
                                                int outh, size_t out_step, int outch, int left, int top,
                                                int activation, float param0, float param1)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int spatial = outw * outh;
    if (i >= spatial * outch) return;
    const int oc = i / spatial;
    const int pos = i - oc * spatial;
    const int y = pos / outw;
    const int x = pos - y * outw;
    float sum = bias ? (float)bias[oc] : 0.f;
    #pragma unroll
    for (int ky = 0; ky < 3; ky++)
    {
        int sy = y + top - ky;
        if ((unsigned)sy >= (unsigned)h) continue;
        #pragma unroll
        for (int kx = 0; kx < 3; kx++)
        {
            int sx = x + left - kx;
            if ((unsigned)sx >= (unsigned)w) continue;
            const T* in = input + sy * w + sx;
            const T* k = weights + ((oc * 3 + ky) * 3 + kx) * inch;
            for (int q = 0; q < inch; q++)
                sum += (float)in[(size_t)q * in_step] * (float)k[q];
        }
    }
    output[oc * out_step + pos] = encode<T>(deconvolution_cuda_activation(sum, activation, param0, param1));
}

// Without overlap each input position produces one complete 2x2 output tile.
// A warp covers eight positions, with four lanes sharing each channel reduction.
static __global__ void deconvolution_direct2x2s2_kernel(const float* input, const float4* weights,
                                                       const float* bias, float2* output, int w, int n,
                                                       int inch4, size_t in_step, size_t out_step)
{
    const int pos = blockIdx.x * 32 + threadIdx.z * 8 + threadIdx.x;
    const unsigned mask = __ballot_sync(0xffffffffu, pos < n);
    if (pos >= n) return;

    const int oc = blockIdx.y;
    const float4* filter = weights + oc * 4 * inch4;
    float sum[4] = {};
    #pragma unroll 2
    for (int q = threadIdx.y; q < inch4; q += 4)
    {
        const float* in = input + (size_t)(q * 4) * in_step + pos;
        const float x0 = in[0];
        const float x1 = in[in_step];
        const float x2 = in[in_step * 2];
        const float x3 = in[in_step * 3];
        #pragma unroll
        for (int t = 0; t < 4; t++)
        {
            const float4 k = filter[t * inch4 + q];
            sum[t] += x0 * k.x;
            sum[t] += x1 * k.y;
            sum[t] += x2 * k.z;
            sum[t] += x3 * k.w;
        }
    }

    #pragma unroll
    for (int t = 0; t < 4; t++)
    {
        sum[t] += __shfl_xor_sync(mask, sum[t], 16);
        sum[t] += __shfl_xor_sync(mask, sum[t], 8);
    }
    if (threadIdx.y != 0) return;

    const float b = bias ? bias[oc] : 0.f;
    // Both the row stride and the channel stride are even in scalar elements.
    float2* dst = output + oc * (out_step / 2) + pos + (pos / w) * w;
    dst[0] = make_float2(sum[0] + b, sum[1] + b);
    dst[w] = make_float2(sum[2] + b, sum[3] + b);
}

template<typename T>
struct alignas(2 * sizeof(T)) DeconvolutionPair
{
    T x;
    T y;
};

// Each lane reconstructs one stride of a single row. Neighboring lanes read
// adjacent columns for each tap, including when the crop starts mid-stride.
template<int K, int S, typename T>
static __global__ void deconvolution_col2im_line_kernel(const float* col, const T* bias, T* output,
                                                        int w, int outw, size_t out_cstep, int crop_left,
                                                        int activation, float param0, float param1)
{
    static_assert(K <= 2 * S, "each phase must have at most two taps");
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group > (outw - 1) / S) return;

    const int oc = blockIdx.y;
    const int ox = group * S;
    const float* src = col + oc * K * w;
    T* dst = output + oc * out_cstep + ox;
    const float b = bias ? (float)bias[oc] : 0.f;
    const int first = group + crop_left / S;
    const int phase = crop_left % S;
    T values[S];
    #pragma unroll
    for (int i = 0; i < S; i++)
    {
        const bool wrap = phase + i >= S;
        const int sx = first + (int)wrap;
        const int k = phase + i - (wrap ? S : 0);
        float sum = b;
        if ((unsigned)sx < (unsigned)w)
            sum += src[k * w + sx];
        if (k + S < K && (unsigned)(sx - 1) < (unsigned)w)
            sum += src[(k + S) * w + (sx - 1)];
        values[i] = encode<T>(deconvolution_cuda_activation(sum, activation, param0, param1));
    }

    if constexpr (S == 2)
    {
        // A channel starts aligned and ox is even. Keep the odd tail scalar.
        if (ox + 1 < outw)
            *reinterpret_cast<DeconvolutionPair<T>*>(dst) = DeconvolutionPair<T>{values[0], values[1]};
        else
            dst[0] = values[0];
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < S; i++)
            if (i < outw - ox) dst[i] = values[i];
    }
}

// With unit dilation, only taps congruent to the output coordinate modulo
// stride can contribute. Visit them in the original ky, kx accumulation order.
static __device__ __forceinline__ float deconvolution_col2im_phase(const float* src, float sum,
                                                                  int w, int h, int raw_x, int raw_y,
                                                                  int kw, int kh, int sw, int sh)
{
    const int sx0 = raw_x / sw;
    const int kx0 = raw_x % sw;
    int sy = raw_y / sh;
    for (unsigned ky = raw_y % sh; ky < (unsigned)kh && sy >= 0; ky += sh, --sy)
    {
        if (sy >= h) continue;
        int sx = sx0;
        for (unsigned kx = kx0; kx < (unsigned)kw && sx >= 0; kx += sw, --sx)
        {
            if (sx < w)
                sum += src[(ky * kw + kx) * (w * h) + sy * w + sx];
        }
    }
    return sum;
}

template<typename T>
__global__ void deconvolution_col2im_kernel(
    const float* col,
    const T* bias,
    T* output,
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

    float sum = bias_term ? (float)bias[oc] : 0.f;
    const int raw_y = oy + crop_top;
    const int raw_x = ox + crop_left;
    const int maxk = kernel_w * kernel_h;
    const int n = h * w;
    if (kernel_w == 2 && kernel_h == 2 && stride_w == 2 && stride_h == 2 && dilation_w == 1 && dilation_h == 1)
    {
        // Non-overlapping 2x2 tiles have at most one contribution per pixel.
        const int sy = raw_y >> 1;
        const int sx = raw_x >> 1;
        if ((unsigned)sy < (unsigned)h && (unsigned)sx < (unsigned)w)
            sum += col[((oc * 2 + (raw_y & 1)) * 2 + (raw_x & 1)) * n + sy * w + sx];
        output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
        return;
    }
    if (kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1)
    {
        #pragma unroll
        for (int ky = 0; ky < 3; ky++)
        {
            const int sy = raw_y - ky * dilation_h;
            if ((unsigned)sy >= (unsigned)h) continue;
            #pragma unroll
            for (int kx = 0; kx < 3; kx++)
            {
                const int sx = raw_x - kx * dilation_w;
                if ((unsigned)sx < (unsigned)w)
                    sum += col[((oc * 3 + ky) * 3 + kx) * n + sy * w + sx];
            }
        }
        output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
        return;
    }
    if (dilation_w == 1 && dilation_h == 1)
    {
        const float* src = col + oc * maxk * n;
        if (kernel_w == 4 && kernel_h == 4 && stride_w == 2 && stride_h == 2)
            sum = deconvolution_col2im_phase(src, sum, w, h, raw_x, raw_y, 4, 4, 2, 2);
        else
            sum = deconvolution_col2im_phase(src, sum, w, h, raw_x, raw_y, kernel_w, kernel_h, stride_w, stride_h);
        output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
        return;
    }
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

    output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
}

template<bool Transposed, typename T, typename W>
__global__ void deconvolution_dynamic_kernel(
    const T* input,
    const W* weight,
    const W* bias,
    int bias_plane,
    size_t bias_cstep,
    T* output,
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
    float act_param1, bool half_arithmetic)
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

    float sum = 0.f;
    if (bias_term)
    {
        const size_t index = Transposed ? oc : (size_t)(oc / bias_plane) * bias_cstep + oc % bias_plane;
        const float value = (float)bias[index];
        sum = sizeof(W) > sizeof(T) ? (float)encode_weight<T>(value) : value;
    }
    for (int q = 0; q < inch; q++)
    {
        const T* inptr = input + (size_t)q * in_cstep;
        const W* kptr = Transposed ? weight + (size_t)oc * maxk * inch + q
                                   : weight + (size_t)q * weight_cstep + (size_t)oc * maxk;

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

                const int k = ky * kernel_w + kx;
                sum += product(inptr[sy * w + sx], kptr[Transposed ? (size_t)k * inch : k], half_arithmetic);
            }
        }
    }

    output[(size_t)oc * out_cstep + spatial] = encode<T>(deconvolution_cuda_activation(sum, activation_type, act_param0, act_param1));
}

// cuBLAS requires matching operand types. Mixed inputs use the same direct
// accumulation as dynamic weights, preserving the activation and output type.
template<bool Transposed>
static int launch_direct(const Deconvolution& layer, const CudaMat& input, const CudaMat& weight, const CudaMat& bias,
                         CudaMat& output, int kernel_w, int kernel_h, const DeconvolutionCudaShape& shape,
                         float act_param0, float act_param1, bool weight_bf16, const Option& opt, cudaStream_t stream)
{
    const int threads_per_block = 256;
    const int blocks_per_grid = (output.c * output.w * output.h - 1) / threads_per_block + 1;
    auto launch = [&](auto input_type, auto weight_type) {
        using T = decltype(input_type);
        using W = decltype(weight_type);
        deconvolution_dynamic_kernel<Transposed><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(input.gpu_data), static_cast<const W*>(weight.gpu_data),
            static_cast<const W*>(bias.gpu_data), bias.w * bias.h * bias.d, bias.cstep,
            static_cast<T*>(output.gpu_data), input.cstep, weight.cstep, output.cstep,
            input.c, input.h, input.w, output.h, output.w, output.c, kernel_w, kernel_h,
            layer.dilation_w, layer.dilation_h, layer.stride_w, layer.stride_h, shape.crop_left, shape.crop_top,
            layer.bias_term, layer.activation_type, act_param0, act_param1, !Transposed && opt.use_fp16_arithmetic);
    };
    if (input.elemsize == 4u && weight.elemsize == 4u)
        launch(float{}, float{});
    else if (input.elemsize == 4u)
    {
        if (weight_bf16) launch(float{}, BFloat16{});
        else launch(float{}, __half{});
    }
    else if (weight.elemsize == 4u)
    {
        if (opt.use_bf16_storage) launch(BFloat16{}, float{});
        else launch(__half{}, float{});
    }
    else if (opt.use_bf16_storage)
        launch(BFloat16{}, BFloat16{});
    else
        launch(__half{}, __half{});

    const cudaError_t err = cudaGetLastError();
    return err == cudaSuccess ? 0 : deconvolution_cuda_error(-1, cudaGetErrorString(err));
}

void deconvolution_cuda_destroy_cublas_handle(void* handle)
{
    if (!handle)
        return;
    const cublasStatus_t status = cublasDestroy((cublasHandle_t)handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        NCNN_LOGE("  *  CUDA Deconvolution destroy_pipeline failed  cublasDestroy returned %d", (int)status);
}

int deconvolution_cuda_create_cublas_handle(void*& dst)
{
    if (dst)
        return 0;
    cublasHandle_t handle = nullptr;
    cublasStatus_t status = cublasCreate(&handle);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        NCNN_LOGE("  *  CUDA Deconvolution upload_model failed  cuBLAS handle setup returned %d", (int)status);
        deconvolution_cuda_destroy_cublas_handle(handle);
        return -233;
    }
    dst = handle;
    return 0;
}

static int deconvolution_cuda_prepare_output(const CudaMat& input_blob, CudaMat& output_blob,
                                            const DeconvolutionCudaShape& shape, int outch, const Option& opt)
{
    if (&input_blob == &output_blob)
        return deconvolution_cuda_error(-100, "input and output must be separate tensors");

    if (output_blob.empty() || output_blob.dims != 3 || output_blob.w != shape.out_w || output_blob.h != shape.out_h ||
        output_blob.d != 1 || output_blob.c != outch || output_blob.elemsize != input_blob.elemsize ||
        output_blob.allocator != opt.blob_cudaallocator || output_blob.gpu_data == input_blob.gpu_data ||
        !output_blob.refcount || NCNN_XADD(output_blob.refcount, 0) != 1)
    {
        output_blob.create(shape.out_w, shape.out_h, outch, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
            return deconvolution_cuda_error(-100, "output allocation failed");
    }

    return 0;
}

int Deconvolution_cuda::deconvolution_cuda(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int inch,
    CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blob.dims != 2 && input_blob.dims != 3)
        return deconvolution_cuda_error(-100, "unsupported input dimensions");
    const size_t bytes = input_blob.elemsize;
    if (bias_term && bias_blob.elemsize != weight_blob.elemsize)
        return deconvolution_cuda_error(-100, "incompatible weight and bias storage");

    const int w = input_blob.w;
    const int h = input_blob.h;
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

    ret = deconvolution_cuda_prepare_output(input_blob, output_blob, shape, num_output, opt);
    if (ret != 0)
        return ret;

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    if (weight_blob.elemsize != bytes)
        return launch_direct<true>(*this, input_blob, weight_blob, bias_blob, output_blob, kernel_w, kernel_h, shape, act_param0, act_param1, weight_storage == WeightBF16, opt, stream);

    const int total = num_output * shape.out_w * shape.out_h;
    const int threads_per_block = 256;
    const int blocks_per_grid = (total - 1) / threads_per_block + 1;
    if (inch <= 16 && kernel_w == 3 && kernel_h == 3 && stride_w == 1 && stride_h == 1 &&
        dilation_w == 1 && dilation_h == 1 && total <= 8192)
    {
        auto launch = [&](auto type) {
            using T = decltype(type);
            deconvolution_direct3x3_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const T*>(input_blob.gpu_data),
                static_cast<const T*>(weight_blob.gpu_data), bias_term ? static_cast<const T*>(bias_blob.gpu_data) : 0,
                static_cast<T*>(output_blob.gpu_data), w, h, inch, input_blob.cstep, shape.out_w, shape.out_h,
                output_blob.cstep, num_output, shape.crop_left, shape.crop_top, activation_type, act_param0, act_param1);
        };
        if (bytes == 4u)
            launch(float{});
        else if (opt.use_bf16_storage)
            launch(BFloat16{});
        else
            launch(__half{});

        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : deconvolution_cuda_error(-1, cudaGetErrorString(err));
    }

    // Limit the direct reduction to 32 input channels per lane and small output grids.
    if (bytes == 4u && kernel_w == 2 && kernel_h == 2 && stride_w == 2 && stride_h == 2 &&
        dilation_w == 1 && dilation_h == 1 && shape.crop_left == 0 && shape.crop_top == 0 &&
        shape.out_w == 2 * w && shape.out_h == 2 * h && activation_type == 0 &&
        inch % 16 == 0 && inch <= 128 && total <= 262144 && num_output <= 65535)
    {
        const dim3 threads_per_block(8, 4, 4);
        const dim3 blocks_per_grid((n + 31) / 32, num_output);
        deconvolution_direct2x2s2_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const float*>(input_blob.gpu_data), static_cast<const float4*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias_blob.gpu_data) : 0, static_cast<float2*>(output_blob.gpu_data),
            w, n, inch / 4, input_blob.cstep, output_blob.cstep);
        const cudaError_t err = cudaGetLastError();
        return err == cudaSuccess ? 0 : deconvolution_cuda_error(-1, cudaGetErrorString(err));
    }

    CudaAllocator* workspace_allocator = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
    if (!workspace_allocator)
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  no stream workspace allocator");
        return -100;
    }
    CudaMat columns(n * m, sizeof(float), workspace_allocator);
    if (columns.empty())
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  GEMM workspace allocation failed");
        return -100;
    }

    const float alpha = 1.f;
    const float beta = 0.f;
    cublasStatus_t status;
    {
        // Keep the stream binding and GEMM submission atomic for concurrent callers.
        const std::lock_guard<std::mutex> lock(cublas_mutex);
        cublasHandle_t handle = (cublasHandle_t)cublas_handle;
        status = cublasSetStream(handle, stream);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA Deconvolution forward failed  cublasSetStream returned %d", (int)status);
            return -233;
        }
        if (bytes == 2u)
        {
            const cudaDataType_t data_type = opt.use_bf16_storage ? CUDA_R_16BF : CUDA_R_16F;
            // An exact widening product and FP32 accumulator preserve the overlap sum.
            // Pedantic mode excludes reduced-precision reductions with arithmetic disabled.
            const cublasComputeType_t compute = opt.use_fp16_arithmetic && !opt.use_bf16_storage
                                              ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
            status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                  n, m, inch, &alpha, input_blob.gpu_data, data_type, (int)input_blob.cstep,
                                  weight_blob.gpu_data, data_type, inch, &beta, columns.gpu_data, CUDA_R_32F,
                                  n, compute, CUBLAS_GEMM_DEFAULT);
        }
        else
        {
            status = cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, m, inch, &alpha, static_cast<const float*>(input_blob.gpu_data),
                                 (int)input_blob.cstep, static_cast<const float*>(weight_blob.gpu_data),
                                 inch, &beta, static_cast<float*>(columns.gpu_data), n);
        }
    }
    // Some CUDA devices do not implement the requested mixed-precision GEMM.
    const bool direct = bytes == 2u && (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH);
    if (direct)
        return launch_direct<true>(*this, input_blob, weight_blob, bias_blob, output_blob, kernel_w, kernel_h, shape, act_param0, act_param1, weight_storage == WeightBF16, opt, stream);
    if (status != CUBLAS_STATUS_SUCCESS)
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  cuBLAS status %d", (int)status);
        return -1;
    }

    auto launch = [&](auto type) {
        using T = decltype(type);
        const float* col = static_cast<const float*>(columns.gpu_data);
        const T* bias = bias_term ? static_cast<const T*>(bias_blob.gpu_data) : 0;
        T* output = static_cast<T*>(output_blob.gpu_data);
        if (h == 1 && shape.out_h == 1 && shape.crop_top == 0 && shape.crop_left >= 0 &&
            kernel_h == 1 && dilation_w == 1 && num_output <= 65535 &&
            ((kernel_w == 4 && stride_w == 2) || (kernel_w == 9 && stride_w == 5)))
        {
            const dim3 blocks_per_grid((shape.out_w - 1) / (stride_w * threads_per_block) + 1, num_output);
            if (stride_w == 2)
                deconvolution_col2im_line_kernel<4, 2><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    col, bias, output, w, shape.out_w, output_blob.cstep, shape.crop_left, activation_type, act_param0, act_param1);
            else
                deconvolution_col2im_line_kernel<9, 5><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    col, bias, output, w, shape.out_w, output_blob.cstep, shape.crop_left, activation_type, act_param0, act_param1);
            return;
        }
        deconvolution_col2im_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            col, bias, output,
            inch,
            h,
            w,
            shape.out_h,
            shape.out_w,
            output_blob.cstep,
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
    };
    if (bytes == 4u)
        launch(float{});
    else if (opt.use_bf16_storage)
        launch(BFloat16{});
    else
        launch(__half{});

    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) return 0;
    return deconvolution_cuda_error(-1, cudaGetErrorString(err));
}

int Deconvolution_cuda::deconvolution_cuda_dynamic(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Deconvolution forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blobs.size() < 2 || (bias_term && input_blobs.size() < 3))
        return deconvolution_cuda_error(-100, "missing dynamic weights or bias");

    const CudaMat& input_blob = input_blobs[0];
    const CudaMat& weight = input_blobs[1];
    const size_t bytes = input_blob.elemsize;
    const bool narrow = opt.use_fp16_storage || opt.use_bf16_storage;
    if (input_blob.empty() || (input_blob.dims != 2 && input_blob.dims != 3)
        || (bytes != 4u && !(bytes == 2u && narrow)))
        return deconvolution_cuda_error(-100, "invalid dynamic input");
    if (weight.empty() || weight.dims != 4 || (weight.elemsize != 4u && !(weight.elemsize == 2u && narrow)))
        return deconvolution_cuda_error(-100, "invalid dynamic weight");
    const CudaMat empty;
    const CudaMat& bias = bias_term ? input_blobs[2] : empty;
    if (bias_term && (bias.empty() || (size_t)bias.w * bias.h * bias.d * bias.c != (size_t)weight.d || bias.elemsize != weight.elemsize))
        return deconvolution_cuda_error(-100, "invalid dynamic bias");

    const int w = input_blob.w;
    const int h = input_blob.h;
    const int inch = input_blob.dims == 3 ? input_blob.c : 1;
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

    if (&input_blobs == &output_blobs)
        return deconvolution_cuda_error(-100, "dynamic inputs and outputs must be separate vectors");

    output_blobs.resize(1);
    CudaMat& output_blob = output_blobs[0];
    ret = deconvolution_cuda_prepare_output(input_blob, output_blob, shape, outch, opt);
    if (ret != 0)
        return ret;

    float act_param0 = 0.f;
    float act_param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        act_param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        act_param1 = activation_params[1];

    return launch_direct<false>(*this, input_blob, weight, bias, output_blob, kernel_w, kernel_h, shape, act_param0, act_param1, opt.use_bf16_storage, opt, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
