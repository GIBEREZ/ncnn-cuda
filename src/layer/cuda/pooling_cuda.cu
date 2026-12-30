// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cuda_runtime.h>
#include <float.h>

namespace ncnn {

static int pooling_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Pooling forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct PoolingStorage16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    __device__ void operator=(float value)
    {
        if constexpr (bf16)
        {
            // Rounding a NaN payload can carry into the sign bit and yield zero.
            const unsigned int raw = __float_as_uint(value);
            bits = (raw & 0x7fffffffu) > 0x7f800000u ? (unsigned short)((raw >> 16) | 0x40u)
                                                      : (unsigned short)((raw + 0x8000u) >> 16);
        }
        else
            bits = __half_as_ushort(__float2half_rn(value));
    }
};

template<typename T>
struct alignas(4 * sizeof(T)) PoolingQuad
{
    T x, y, z, w;
};

template<bool MAX_POOL>
static __device__ __forceinline__ float pooling_combine(float a, float b)
{
    return MAX_POOL ? fmaxf(a, b) : a + b;
}

template<bool MAX_POOL>
static __device__ __forceinline__ float pooling_warp_reduce(float value)
{
    for (int offset = 16; offset; offset >>= 1)
        value = pooling_combine<MAX_POOL>(value, __shfl_down_sync(0xffffffff, value, offset));
    return value;
}

template<bool MAX_POOL, typename T>
__global__ void pooling_global_kernel(const T* input, T* output, int size, size_t cstep, int quads)
{
    __shared__ float warp_values[16];

    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    const T* ptr = input + q * cstep;
    const float init = MAX_POOL ? -FLT_MAX : 0.f;
    float a = init, b = init, c = init, d = init;
    for (int i = tid; i < quads; i += blockDim.x)
    {
        const PoolingQuad<T> v = reinterpret_cast<const PoolingQuad<T>*>(ptr)[i];
        a = pooling_combine<MAX_POOL>(a, v.x);
        b = pooling_combine<MAX_POOL>(b, v.y);
        c = pooling_combine<MAX_POOL>(c, v.z);
        d = pooling_combine<MAX_POOL>(d, v.w);
    }

    float value = pooling_combine<MAX_POOL>(pooling_combine<MAX_POOL>(a, b), pooling_combine<MAX_POOL>(c, d));
    // Exclude channel padding. Unowned views take the scalar path for the entire plane.
    for (size_t i = (size_t)quads * 4 + tid; i < size; i += blockDim.x)
        value = pooling_combine<MAX_POOL>(value, ptr[i]);

    const int lane = tid & 31;
    const int warp = tid >> 5;
    value = pooling_warp_reduce<MAX_POOL>(value);
    if (lane == 0)
        warp_values[warp] = value;
    __syncthreads();

    if (warp == 0)
    {
        value = lane < blockDim.x / 32 ? warp_values[lane] : init;
        value = pooling_warp_reduce<MAX_POOL>(value);
        if (lane == 0)
            output[q] = MAX_POOL ? value : value / size;
    }
}

// A warp reduces one small plane. A 3-D 1x1 output still has padded channel strides.
template<bool MAX_POOL, typename T>
__global__ void pooling_small_plane_kernel(const T* input, T* output, int size, size_t cstep,
                                           int channels, size_t output_stride)
{
    const int q = blockIdx.x * blockDim.y + threadIdx.y;
    if (q >= channels)
        return;

    const T* plane = input + q * cstep;
    float value = MAX_POOL ? -FLT_MAX : 0.f;
    for (int i = threadIdx.x; i < size; i += 32)
        value = MAX_POOL ? fmaxf(value, plane[i]) : value + plane[i];

    value = pooling_warp_reduce<MAX_POOL>(value);
    if (threadIdx.x == 0)
        output[q * output_stride] = MAX_POOL ? value : value / size;
}

template<typename T>
static int launch_small_plane(const CudaMat& input, CudaMat& output, int method, cudaStream_t stream)
{
    const dim3 threads_per_block(32, 4);
    const int blocks_per_grid = (input.c + threads_per_block.y - 1) / threads_per_block.y;
    const T* src = static_cast<const T*>(input.gpu_data);
    T* dst = static_cast<T*>(output.gpu_data);
    const size_t output_stride = output.dims == 1 ? 1 : output.cstep;
    if (method == Pooling::PoolMethod_MAX)
        pooling_small_plane_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, input.w * input.h, input.cstep, input.c, output_stride);
    else
        pooling_small_plane_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(src, dst, input.w * input.h, input.cstep, input.c, output_stride);
    return pooling_check_launch();
}

// Match the CPU window reduction, including unordered comparisons.
static __device__ __forceinline__ float pooling_max(float a, float b, int index)
{
#if defined(_MSC_VER) && defined(_WIN64) && defined(NDEBUG)
    // MSVC x64 Release reduces four inputs per loop with MAXSS.
    // Only the first comparison of each group prefers the accumulator on NaN.
    if (index % 4 != 0)
        return a > b ? a : b;
#else
    (void)index;
#endif
    return a < b ? b : a;
}

// Each lane loads two adjacent columns. The third column belongs to a neighboring lane.
template<typename T>
struct alignas(2 * sizeof(T)) PoolingPair
{
    T x;
    T y;
};

template<bool MAX_POOL, typename T>
__global__ void pooling_3x3s2_kernel(const T* input, T* output, int w, int h, size_t cstep,
                                        int outw, int outh, size_t out_cstep, int pad_left, int pad_top)
{
    const int lane = threadIdx.x;
    const int ox = blockIdx.x * 32 + lane;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    if (oy >= outh)
        return;

    const T* plane = input + blockIdx.z * cstep;
    const int x = ox * 2;
    const int y = oy * 2 - pad_top;
    const int neighbor = pad_left ? (lane + 31) % 32 : (lane + 1) % 32;
    const float padding = MAX_POOL ? -FLT_MAX : 0.f;
    // Keep the CPU row-major order for both unordered comparisons and FP32 additions.
    float value = 0.f;
    #pragma unroll
    for (int dy = 0; dy < 3; dy++)
    {
        float left = padding;
        float right = padding;
        if ((unsigned)(y + dy) < (unsigned)h && x < w)
        {
            const PoolingPair<T> pair = *reinterpret_cast<const PoolingPair<T>*>(plane + (y + dy) * w + x);
            left = pair.x;
            right = pair.y;
        }

        float third = __shfl_sync(0xffffffff, pad_left ? right : left, neighbor);
        if (lane == (pad_left ? 0 : 31))
        {
            const int ix = pad_left ? x - 1 : x + 2;
            third = padding;
            if ((unsigned)(y + dy) < (unsigned)h && (unsigned)ix < (unsigned)w)
                third = plane[(y + dy) * w + ix];
        }

        const float a = pad_left ? third : left;
        const float b = pad_left ? left : right;
        const float c = pad_left ? right : third;
        if constexpr (MAX_POOL)
        {
            value = dy == 0 ? a : pooling_max(value, a, dy * 3);
            value = pooling_max(value, b, dy * 3 + 1);
            value = pooling_max(value, c, dy * 3 + 2);
        }
        else
        {
            value += a;
            value += b;
            value += c;
        }
    }

    if (ox < outw)
        output[blockIdx.z * out_cstep + oy * outw + ox] = MAX_POOL ? value : value / 9.f;
}

template<typename T>
static __device__ __forceinline__ float pooling_load(const T* ptr)
{
    return *ptr;
}

static __device__ __forceinline__ float pooling_load(const float* ptr)
{
    return __ldg(ptr);
}

template<int KW, int KH, int POOL_METHOD, int INCLUDE_PAD, typename T>
__global__ void pooling_window_kernel(const T* input, T* output,
                                      int w, int h, int cstep,
                                      int outw, int outh, size_t out_cstep,
                                      int kernel_w, int kernel_h, int stride_w, int stride_h,
                                      int input_pad_left, int input_pad_top,
                                      int pad_left, int pad_right, int pad_top, int pad_bottom,
                                      int border_w, int border_h, int wtailpad, int htailpad)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int q = blockIdx.z * blockDim.z + threadIdx.z;
    if (ox >= outw || oy >= outh)
        return;

    const int kw_count = KW > 0 ? KW : kernel_w;
    const int kh_count = KH > 0 ? KH : kernel_h;
    const int sy0 = oy * stride_h;
    const int sx0 = ox * stride_w;
    const T* channel = input + q * cstep;

    if (POOL_METHOD == 0)
    {
        float value = -FLT_MAX;
        #pragma unroll
        for (int ky = 0; ky < kh_count; ky++)
        {
            const int sy = sy0 + ky;
            const int iy = sy - input_pad_top;
            const bool y_inside = (unsigned)iy < (unsigned)h;
            #pragma unroll
            for (int kx = 0; kx < kw_count; kx++)
            {
                const int sx = sx0 + kx;
                const int ix = sx - input_pad_left;
                const bool inside = y_inside && (unsigned)ix < (unsigned)w;
                if constexpr (KW == 2 || KW == 3)
                {
                    // Only padding contributes -FLT_MAX. Real inputs can all be -infinity.
                    const float v = inside ? pooling_load(channel + iy * w + ix) : -FLT_MAX;
                    const int k = ky * KW + kx;
                    value = k == 0 ? v : pooling_max(value, v, k);
                }
                else if (inside)
                    value = fmaxf(value, pooling_load(channel + iy * w + ix));
            }
        }
        output[q * out_cstep + oy * outw + ox] = value;
        return;
    }

    if (INCLUDE_PAD)
    {
        float sum = 0.f;
        #pragma unroll
        for (int ky = 0; ky < kh_count; ky++)
        {
            const int sy = sy0 + ky;
            const int iy = sy - input_pad_top;
            const bool y_inside = iy >= 0 && iy < h;
            #pragma unroll
            for (int kx = 0; kx < kw_count; kx++)
            {
                const int sx = sx0 + kx;
                const int ix = sx - input_pad_left;
                if (y_inside && ix >= 0 && ix < w)
                    sum += pooling_load(channel + iy * w + ix);
            }
        }
        output[q * out_cstep + oy * outw + ox] = sum / (kernel_w * kernel_h);
        return;
    }

    float sum = 0.f;
    int area = 0;
    #pragma unroll
    for (int ky = 0; ky < kh_count; ky++)
    {
        const int sy = sy0 + ky;
        if (sy < pad_top)
            continue;
        if (sy >= border_h - pad_bottom - htailpad)
            break;

        const int iy = sy - input_pad_top;
        const bool y_inside = iy >= 0 && iy < h;
        #pragma unroll
        for (int kx = 0; kx < kw_count; kx++)
        {
            const int sx = sx0 + kx;
            if (sx < pad_left)
                continue;
            if (sx >= border_w - pad_right - wtailpad)
                break;

            const int ix = sx - input_pad_left;
            if (y_inside && ix >= 0 && ix < w)
                sum += pooling_load(channel + iy * w + ix);
            area++;
        }
    }

    output[q * out_cstep + oy * outw + ox] = sum / area;
}

template<bool MAX_POOL, typename T>
__global__ void pooling_adaptive_kernel(const T* input, T* output,
                                        int w, int h, int cstep,
                                        int outw, int outh, size_t out_cstep)
{
    const int ox = blockIdx.x * blockDim.x + threadIdx.x;
    const int oy = blockIdx.y * blockDim.y + threadIdx.y;
    const int q = blockIdx.z;
    if (ox >= outw || oy >= outh)
        return;

    const int iw0 = w * ox / outw;
    const int iw1 = (w * (ox + 1) + outw - 1) / outw;
    const int ih0 = h * oy / outh;
    const int ih1 = (h * (oy + 1) + outh - 1) / outh;
    const int wk = iw1 - iw0;
    const int hk = ih1 - ih0;
    const T* channel = input + q * cstep;

    float value = MAX_POOL ? -FLT_MAX : 0.f;
    for (int iy = ih0; iy < ih1; iy++)
    {
        for (int ix = iw0; ix < iw1; ix++)
        {
            const float v = pooling_load(channel + iy * w + ix);
            if (MAX_POOL)
                value = fmaxf(value, v);
            else
                value += v;
        }
    }

    if (!MAX_POOL)
        value = value / hk / wk;
    output[q * out_cstep + oy * outw + ox] = value;
}

template<int KW, int KH, typename T>
static int launch_pooling_window(const CudaMat& input_blob, CudaMat& output_blob,
                                 int pooling_type, int include_pad,
                                 int kernel_w, int kernel_h, int stride_w, int stride_h,
                                 int input_pad_left, int input_pad_top,
                                 int pad_left, int pad_right, int pad_top, int pad_bottom,
                                 int outw, int outh, int border_w, int border_h,
                                 int wtailpad, int htailpad, cudaStream_t stream)
{
    // Keep a compact output plane in one block and cover several channels together.
    const bool small_plane = outw <= 8 && outh <= 8;
    const unsigned int channels_per_block = small_plane && input_blob.c % 4 == 0 ? 4 : 1;
    const dim3 threads_per_block(small_plane ? 8 : 16, small_plane ? 8 : 16, channels_per_block);
    const dim3 blocks_per_grid((outw + threads_per_block.x - 1) / threads_per_block.x, (outh + threads_per_block.y - 1) / threads_per_block.y, input_blob.c / channels_per_block);

    const T* input = static_cast<const T*>(input_blob.gpu_data);
    T* output = static_cast<T*>(output_blob.gpu_data);

    if (pooling_type == 0)
    {
        pooling_window_kernel<KW, KH, 0, 0><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            input, output, input_blob.w, input_blob.h, (int)input_blob.cstep,
            outw, outh, output_blob.cstep,
            kernel_w, kernel_h, stride_w, stride_h,
            input_pad_left, input_pad_top,
            pad_left, pad_right, pad_top, pad_bottom,
            border_w, border_h, wtailpad, htailpad);
    }
    else if (include_pad)
    {
        pooling_window_kernel<KW, KH, 1, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            input, output, input_blob.w, input_blob.h, (int)input_blob.cstep,
            outw, outh, output_blob.cstep,
            kernel_w, kernel_h, stride_w, stride_h,
            input_pad_left, input_pad_top,
            pad_left, pad_right, pad_top, pad_bottom,
            border_w, border_h, wtailpad, htailpad);
    }
    else
    {
        pooling_window_kernel<KW, KH, 1, 0><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            input, output, input_blob.w, input_blob.h, (int)input_blob.cstep,
            outw, outh, output_blob.cstep,
            kernel_w, kernel_h, stride_w, stride_h,
            input_pad_left, input_pad_top,
            pad_left, pad_right, pad_top, pad_bottom,
            border_w, border_h, wtailpad, htailpad);
    }

    return pooling_check_launch();
}

template<typename T>
static int pooling_typed(const Pooling& layer, const CudaMat& input_blob, CudaMat& output_blob, const PoolingCudaPadding& padding, cudaStream_t stream)
{
    const int w = input_blob.w;
    const int h = input_blob.h;
    const int channels = input_blob.c;
    const int outw = output_blob.w;
    const int outh = output_blob.h;

    if (layer.global_pooling)
    {
        const int size = w * h;
        if (size <= 256)
            return launch_small_plane<T>(input_blob, output_blob, layer.pooling_type, stream);

        // A full CudaMat has 16-byte aligned channels. Views may start at an arbitrary offset.
        const int quads = input_blob.refcount ? size / 4 : 0;
        const int threads_per_block = size >= 4096 ? 512 : size >= 1024 ? 256 : 64;
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        T* output = static_cast<T*>(output_blob.gpu_data);
        if (layer.pooling_type == Pooling::PoolMethod_MAX)
            pooling_global_kernel<true><<<channels, threads_per_block, 0, stream>>>(input, output, size, input_blob.cstep, quads);
        else
            pooling_global_kernel<false><<<channels, threads_per_block, 0, stream>>>(input, output, size, input_blob.cstep, quads);

        return pooling_check_launch();
    }

    if (layer.adaptive_pooling)
    {
        const dim3 threads_per_block(16, 16);
        const dim3 blocks_per_grid((outw + threads_per_block.x - 1) / threads_per_block.x, (outh + threads_per_block.y - 1) / threads_per_block.y, channels);

        if (layer.pooling_type == Pooling::PoolMethod_MAX)
        {
            pooling_adaptive_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data),
                static_cast<T*>(output_blob.gpu_data),
                w, h, (int)input_blob.cstep, outw, outh, output_blob.cstep);
        }
        else
        {
            pooling_adaptive_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data),
                static_cast<T*>(output_blob.gpu_data),
                w, h, (int)input_blob.cstep, outw, outh, output_blob.cstep);
        }

        return pooling_check_launch();
    }

    const int border_w = w + padding.left + padding.right;
    const int border_h = h + padding.top + padding.bottom;
    if (outw == 1 && outh == 1 && layer.kernel_w == w && layer.kernel_h == h && w * h <= 256
            && !(layer.pooling_type == Pooling::PoolMethod_MAX && w == h && (w == 2 || w == 3))
            && padding.left == 0 && padding.right == 0 && padding.top == 0 && padding.bottom == 0
            && layer.pad_left == 0 && layer.pad_right == 0 && layer.pad_top == 0 && layer.pad_bottom == 0)
        return launch_small_plane<T>(input_blob, output_blob, layer.pooling_type, stream);

    if ((layer.pooling_type == Pooling::PoolMethod_MAX || layer.avgpool_count_include_pad)
            && layer.kernel_w == 3 && layer.kernel_h == 3
            && layer.stride_w == 2 && layer.stride_h == 2 && (padding.left == 0 || padding.left == 1)
            && w >= 32 && w % 2 == 0 && input_blob.cstep % 2 == 0 && (uintptr_t)input_blob.gpu_data % alignof(PoolingPair<T>) == 0)
    {
        const dim3 threads_per_block(32, 4);
        const dim3 blocks_per_grid((outw + 31) / 32, (outh + threads_per_block.y - 1) / threads_per_block.y, channels);
        const T* input = static_cast<const T*>(input_blob.gpu_data);
        T* output = static_cast<T*>(output_blob.gpu_data);
        if (layer.pooling_type == Pooling::PoolMethod_MAX)
            pooling_3x3s2_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, w, h, input_blob.cstep, outw, outh, output_blob.cstep, padding.left, padding.top);
        else
            pooling_3x3s2_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, w, h, input_blob.cstep, outw, outh, output_blob.cstep, padding.left, padding.top);
        return pooling_check_launch();
    }

    if (layer.kernel_w == 2 && layer.kernel_h == 2)
    {
        return launch_pooling_window<2, 2, T>(input_blob, output_blob, layer.pooling_type, layer.avgpool_count_include_pad,
                                           layer.kernel_w, layer.kernel_h, layer.stride_w, layer.stride_h,
                                           padding.left, padding.top,
                                           layer.pad_left, layer.pad_right, layer.pad_top, layer.pad_bottom,
                                           outw, outh, border_w, border_h, padding.wtail, padding.htail, stream);
    }
    if (layer.kernel_w == 3 && layer.kernel_h == 3)
    {
        return launch_pooling_window<3, 3, T>(input_blob, output_blob, layer.pooling_type, layer.avgpool_count_include_pad,
                                           layer.kernel_w, layer.kernel_h, layer.stride_w, layer.stride_h,
                                           padding.left, padding.top,
                                           layer.pad_left, layer.pad_right, layer.pad_top, layer.pad_bottom,
                                           outw, outh, border_w, border_h, padding.wtail, padding.htail, stream);
    }

    return launch_pooling_window<0, 0, T>(input_blob, output_blob, layer.pooling_type, layer.avgpool_count_include_pad,
                                       layer.kernel_w, layer.kernel_h, layer.stride_w, layer.stride_h,
                                       padding.left, padding.top,
                                       layer.pad_left, layer.pad_right, layer.pad_top, layer.pad_bottom,
                                       outw, outh, border_w, border_h, padding.wtail, padding.htail, stream);
}

// Max pooling selects an existing signed code. Padding is the lowest code,
// including a window wholly outside the image. Channel padding is never read.
static __global__ void pooling_global_int8_kernel(const signed char* input, signed char* output,
                                                   int size, size_t cstep, int channels)
{
    const int q = blockIdx.x * blockDim.y + threadIdx.y;
    if (q >= channels)
        return;

    const signed char* plane = input + q * cstep;
    int value = -128;
    for (int i = threadIdx.x; i < size; i += 32)
        value = max(value, (int)plane[i]);
    for (int offset = 16; offset; offset >>= 1)
        value = max(value, __shfl_down_sync(0xffffffff, value, offset));
    if (threadIdx.x == 0)
        output[q] = (signed char)value;
}

template<bool Adaptive>
static __global__ void pooling_int8_kernel(const signed char* input, signed char* output,
                                           int w, int h, size_t cstep, int outw, int outh, size_t out_cstep,
                                           int kw, int kh, int sw, int sh, int left, int top)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= outw || y >= outh)
        return;

    const int sx = Adaptive ? w * x / outw : x * sw - left;
    const int sy = Adaptive ? h * y / outh : y * sh - top;
    const int ex = Adaptive ? (w * (x + 1) + outw - 1) / outw : min(w, sx + kw);
    const int ey = Adaptive ? (h * (y + 1) + outh - 1) / outh : min(h, sy + kh);
    const signed char* plane = input + blockIdx.z * cstep;
    int value = -128;
    for (int iy = max(0, sy); iy < ey; iy++)
        for (int ix = max(0, sx); ix < ex; ix++)
            value = max(value, (int)plane[iy * w + ix]);
    output[blockIdx.z * out_cstep + y * outw + x] = (signed char)value;
}

static int pooling_int8(const Pooling& layer, const CudaMat& input_blob, CudaMat& output_blob, const PoolingCudaPadding& padding, cudaStream_t stream)
{
    const signed char* input = static_cast<const signed char*>(input_blob.gpu_data);
    signed char* output = static_cast<signed char*>(output_blob.gpu_data);
    const int w = input_blob.w;
    const int h = input_blob.h;
    const int outw = output_blob.w;
    const int outh = output_blob.h;
    if (layer.global_pooling)
    {
        const dim3 threads_per_block(32, 4);
        const int blocks_per_grid = (input_blob.c + 3) / 4;
        pooling_global_int8_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, w * h, input_blob.cstep, input_blob.c);
    }
    else
    {
        const dim3 threads_per_block(16, 8);
        const dim3 blocks_per_grid((outw + 15) / 16, (outh + 7) / 8, input_blob.c);
        if (layer.adaptive_pooling)
            pooling_int8_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, w, h, input_blob.cstep, outw, outh, output_blob.cstep, 0, 0, 0, 0, 0, 0);
        else
            pooling_int8_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, w, h, input_blob.cstep, outw, outh, output_blob.cstep,
                layer.kernel_w, layer.kernel_h, layer.stride_w, layer.stride_h, padding.left, padding.top);
    }
    return pooling_check_launch();
}

int pooling_cuda(const Pooling& layer, const CudaMat& input_blob, CudaMat& output_blob, const PoolingCudaPadding& padding, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Pooling forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (input_blob.elemsize == 1u && opt.use_int8_storage && layer.pooling_type == Pooling::PoolMethod_MAX)
        return pooling_int8(layer, input_blob, output_blob, padding, stream);
    if (input_blob.elemsize == 4u)
        return pooling_typed<float>(layer, input_blob, output_blob, padding, stream);
    if (input_blob.elemsize == 2u && opt.use_bf16_storage)
        return pooling_typed<PoolingStorage16<true>>(layer, input_blob, output_blob, padding, stream);
    if (input_blob.elemsize == 2u && opt.use_fp16_storage && !opt.use_bf16_storage)
        return pooling_typed<PoolingStorage16<false>>(layer, input_blob, output_blob, padding, stream);
    NCNN_LOGE("  *  CUDA Pooling forward failed  unsupported input storage");
    return -1;
}

} // namespace ncnn
#endif // NCNN_CUDA
