// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolution3d_cuda.h"

#if NCNN_CUDA

#include "command.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <limits.h>
#include <mutex>

namespace ncnn {

static int convolution3d_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Convolution3D forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static int convolution3d_bind_stream(CudaCompute& cmd, cublasHandle_t& handle, cudaStream_t& stream)
{
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Convolution3D forward failed  get_stream returned %d", ret);
        return ret;
    }
    const int handle_ret = cmd.get_cublas_handle(handle);
    if (handle_ret != 0)
        NCNN_LOGE("  *  CUDA Convolution3D forward failed  get cuBLAS handle returned %d", handle_ret);
    return handle_ret;
}

static __device__ __forceinline__ float convolution3d_cuda_activation(float v, int activation_type, float param0, float param1)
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

static __device__ __forceinline__ unsigned short pack16(float value, bool bf16)
{
    // NCNN rounds BF16 halfway cases up in unsigned bit representation.
    return bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16)
                : __half_as_ushort(__float2half_rn(value));
}

static __device__ __forceinline__ float unpack16(unsigned short bits, bool bf16)
{
    return bf16 ? __uint_as_float((unsigned)bits << 16) : __half2float(__ushort_as_half(bits));
}

static __device__ __forceinline__ float convolution3d_load(float value, bool)
{
    return value;
}

static __device__ __forceinline__ float convolution3d_load(unsigned short value, bool bf16)
{
    return unpack16(value, bf16);
}

static __device__ __forceinline__ void convolution3d_store(float& dst, float value, bool)
{
    dst = value;
}

static __device__ __forceinline__ void convolution3d_store(unsigned short& dst, float value, bool bf16)
{
    dst = pack16(value, bf16);
}

#define CONVOLUTION3D_CUDA_WINOGRAD_TILE 2
#define CONVOLUTION3D_CUDA_WINOGRAD_SIZE 4
#define CONVOLUTION3D_CUDA_WINOGRAD_TRANSFORM 64

// Sizes here are FP32 element counts, including transformed weights and both activations.
static constexpr size_t winograd_element_limit = (512u * 1024u * 1024u) / sizeof(float);
static constexpr bool winograd_fits(size_t weights, size_t input, size_t output)
{
    return weights <= winograd_element_limit &&
           input <= winograd_element_limit - weights &&
           output <= winograd_element_limit - weights - input;
}

static_assert(winograd_fits(64, winograd_element_limit - 128, 64), "Winograd budget boundary");
static_assert(!winograd_fits(64, winograd_element_limit - 128, 65), "Winograd budget overflow");

static __device__ __forceinline__ void convolution3d_cuda_winograd_input_1d(const float* d, float* out)
{
    out[0] = d[0] - d[2];
    out[1] = d[1] + d[2];
    out[2] = d[2] - d[1];
    out[3] = d[1] - d[3];
}

template<typename T>
static __device__ void convolution3d_winograd_weight(
    const T* weight,
    float* transformed_weight,
    int inch,
    int outch,
    bool bf16,
    int index)
{
    if (index >= inch * outch)
        return;

    const int oc = index / inch;
    const int q = index - oc * inch;
    const T* g0 = weight + ((size_t)oc * inch + q) * 27;
    const float ktm[4][3] = {
        {1.f, 0.f, 0.f},
        {0.5f, 0.5f, 0.5f},
        {0.5f, -0.5f, 0.5f},
        {0.f, 0.f, 1.f}
    };

    float tx[3][3][4];
#pragma unroll
    for (int z = 0; z < 3; z++)
    {
#pragma unroll
        for (int y = 0; y < 3; y++)
        {
            const T* row = g0 + (z * 3 + y) * 3;
            const float g[3] = {convolution3d_load(row[0], bf16), convolution3d_load(row[1], bf16), convolution3d_load(row[2], bf16)};
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                tx[z][y][i] = g[0] * ktm[i][0] + g[1] * ktm[i][1] + g[2] * ktm[i][2];
            }
        }
    }

    float ty[3][4][4];
#pragma unroll
    for (int z = 0; z < 3; z++)
    {
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                ty[z][j][i] = tx[z][0][i] * ktm[j][0] + tx[z][1][i] * ktm[j][1] + tx[z][2][i] * ktm[j][2];
            }
        }
    }

#pragma unroll
    for (int k = 0; k < 4; k++)
    {
#pragma unroll
        for (int j = 0; j < 4; j++)
        {
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const int transform_index = (k * 4 + j) * 4 + i;
                transformed_weight[((size_t)transform_index * outch + oc) * inch + q] =
                    ty[0][j][i] * ktm[k][0] + ty[1][j][i] * ktm[k][1] + ty[2][j][i] * ktm[k][2];
            }
        }
    }
}

static __global__ void convolution3d_winograd_weight_kernel(
    const float* weight, float* transformed_weight, int inch, int outch)
{
    convolution3d_winograd_weight(weight, transformed_weight, inch, outch, false,
                                  blockIdx.x * blockDim.x + threadIdx.x);
}

template<typename T>
__global__ void convolution3d_winograd_input_kernel(
    const T* input,
    float* transformed_input,
    int inw,
    int inh,
    int ind,
    int inch,
    int in_cstep,
    int block_w,
    int block_h,
    int block_d,
    int block_count,
    int pad_left,
    int pad_top,
    int pad_front,
    float pad_value,
    bool bf16,
    const T* weight,
    float* transformed_weight,
    int outch)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= inch * block_count)
    {
        // Narrow filters use per-forward scratch. Their independent transform
        // runs in the tail of the input grid, before the same-stream GEMM.
        if constexpr (sizeof(T) == 2u)
            convolution3d_winograd_weight(weight, transformed_weight, inch, outch, bf16, index - inch * block_count);
        return;
    }

    const int q = index / block_count;
    const int block = index - q * block_count;
    const int bz = block / (block_w * block_h);
    const int rem = block - bz * block_w * block_h;
    const int by = rem / block_w;
    const int bx = rem - by * block_w;

    const int x0 = bx * CONVOLUTION3D_CUDA_WINOGRAD_TILE - pad_left;
    const int y0 = by * CONVOLUTION3D_CUDA_WINOGRAD_TILE - pad_top;
    const int z0 = bz * CONVOLUTION3D_CUDA_WINOGRAD_TILE - pad_front;
    const T* inptr = input + (size_t)q * in_cstep;

    float d[4][4][4];
#pragma unroll
    for (int z = 0; z < 4; z++)
    {
#pragma unroll
        for (int y = 0; y < 4; y++)
        {
#pragma unroll
            for (int x = 0; x < 4; x++)
            {
                const int ix = x0 + x;
                const int iy = y0 + y;
                const int iz = z0 + z;
                d[z][y][x] = (unsigned)ix < (unsigned)inw && (unsigned)iy < (unsigned)inh && (unsigned)iz < (unsigned)ind
                                 ? convolution3d_load(inptr[((size_t)iz * inh + iy) * inw + ix], bf16)
                                 : pad_value;
            }
        }
    }

    float tx[4][4][4];
#pragma unroll
    for (int z = 0; z < 4; z++)
    {
#pragma unroll
        for (int y = 0; y < 4; y++)
        {
            convolution3d_cuda_winograd_input_1d(d[z][y], tx[z][y]);
        }
    }

    float ty[4][4][4];
#pragma unroll
    for (int z = 0; z < 4; z++)
    {
#pragma unroll
        for (int x = 0; x < 4; x++)
        {
            float values[4] = {tx[z][0][x], tx[z][1][x], tx[z][2][x], tx[z][3][x]};
            float out[4];
            convolution3d_cuda_winograd_input_1d(values, out);
#pragma unroll
            for (int y = 0; y < 4; y++)
                ty[z][y][x] = out[y];
        }
    }

#pragma unroll
    for (int y = 0; y < 4; y++)
    {
#pragma unroll
        for (int x = 0; x < 4; x++)
        {
            float values[4] = {ty[0][y][x], ty[1][y][x], ty[2][y][x], ty[3][y][x]};
            float out[4];
            convolution3d_cuda_winograd_input_1d(values, out);
#pragma unroll
            for (int z = 0; z < 4; z++)
            {
                const int transform_index = (z * 4 + y) * 4 + x;
                transformed_input[((size_t)transform_index * inch + q) * block_count + block] = out[z];
            }
        }
    }
}

// For short reductions, project all four x coefficients of a Winograd
// row in one block. The first inverse transform halves the output panel
// before it leaves shared memory. Each warp owns one x coefficient.
template<int Alignment>
struct alignas(Alignment) Convolution3DQuadStorage
{
    float v[4];
};

template<int Alignment>
static __global__ void convolution3d_winograd_project_x_kernel(
    const float* __restrict__ input, const float* __restrict__ weight,
    float* __restrict__ output, int inch, int outch, int blocks)
{
    using Convolution3DQuad = Convolution3DQuadStorage<Alignment>;
    __shared__ Convolution3DQuad partial[4][16][8];
    const int t = blockIdx.z * 4 + threadIdx.z;
    const int x = blockIdx.x * 32 + threadIdx.x * 4;
    const int oc = blockIdx.y * 16 + threadIdx.y;
    const float* src = input + t * inch * blocks + x;
    const float* filter = weight + (t * outch + oc) * inch;
    Convolution3DQuad sum[4] = {};
    for (int q = 0; q < inch; q += 4)
    {
        Convolution3DQuad w[4];
#pragma unroll
        for (int i = 0; i < 4; i++)
            w[i] = *reinterpret_cast<const Convolution3DQuad*>(filter + i * 4 * inch + q);
#pragma unroll
        for (int k = 0; k < 4; k++)
        {
            const Convolution3DQuad a = *reinterpret_cast<const Convolution3DQuad*>(src + (q + k) * blocks);
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    sum[i].v[j] = fmaf(a.v[j], w[i].v[k], sum[i].v[j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        partial[threadIdx.z][threadIdx.y + 4 * i][threadIdx.x] = sum[i];
    __syncthreads();

    // Redistribute the 16 output channels across all four warps.
    const int row = threadIdx.y + 4 * threadIdx.z;
    const Convolution3DQuad a = partial[0][row][threadIdx.x];
    const Convolution3DQuad b = partial[1][row][threadIdx.x];
    const Convolution3DQuad c = partial[2][row][threadIdx.x];
    const Convolution3DQuad d = partial[3][row][threadIdx.x];
    Convolution3DQuad u, v;
#pragma unroll
    for (int j = 0; j < 4; j++)
    {
        u.v[j] = a.v[j] + b.v[j] + c.v[j];
        v.v[j] = b.v[j] - c.v[j] - d.v[j];
    }
    float* dst = output + (blockIdx.z * 2 * outch + blockIdx.y * 16 + row) * blocks + x;
    *reinterpret_cast<Convolution3DQuad*>(dst) = u;
    *reinterpret_cast<Convolution3DQuad*>(dst + outch * blocks) = v;
}

template<typename T, bool ProjectedX>
__global__ void convolution3d_winograd_output_kernel(
    const float* transformed_output,
    const float* bias,
    T* output,
    int outw,
    int outh,
    int outd,
    int outch,
    int out_cstep,
    int block_w,
    int block_h,
    int block_d,
    int block_count,
    int bias_term,
    int activation_type,
    float param0,
    float param1,
    bool bf16)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= outch * block_count)
        return;

    const int oc = index / block_count;
    const int block = index - oc * block_count;
    const int bz = block / (block_w * block_h);
    const int rem = block - bz * block_w * block_h;
    const int by = rem / block_w;
    const int bx = rem - by * block_w;

    constexpr int width = ProjectedX ? 2 : 4;
    float tx[4][4][2];
#pragma unroll
    for (int z = 0; z < 4; z++)
    {
#pragma unroll
        for (int y = 0; y < 4; y++)
        {
            float m[width];
#pragma unroll
            for (int x = 0; x < width; x++)
            {
                const int transform_index = (z * 4 + y) * width + x;
                m[x] = transformed_output[((size_t)transform_index * outch + oc) * block_count + block];
            }
            if constexpr (ProjectedX)
            {
                tx[z][y][0] = m[0];
                tx[z][y][1] = m[1];
            }
            else
            {
                tx[z][y][0] = m[0] + m[1] + m[2];
                tx[z][y][1] = m[1] - m[2] - m[3];
            }
        }
    }

    float ty[4][2][2];
#pragma unroll
    for (int z = 0; z < 4; z++)
    {
#pragma unroll
        for (int x = 0; x < 2; x++)
        {
            ty[z][0][x] = tx[z][0][x] + tx[z][1][x] + tx[z][2][x];
            ty[z][1][x] = tx[z][1][x] - tx[z][2][x] - tx[z][3][x];
        }
    }

    float values[2][2][2];
#pragma unroll
    for (int y = 0; y < 2; y++)
    {
#pragma unroll
        for (int x = 0; x < 2; x++)
        {
            values[0][y][x] = ty[0][y][x] + ty[1][y][x] + ty[2][y][x];
            values[1][y][x] = ty[1][y][x] - ty[2][y][x] - ty[3][y][x];
        }
    }

    const float b = bias_term ? bias[oc] : 0.f;
    T* outptr = output + (size_t)oc * out_cstep;
    const int x0 = bx * CONVOLUTION3D_CUDA_WINOGRAD_TILE;
    const int y0 = by * CONVOLUTION3D_CUDA_WINOGRAD_TILE;
    const int z0 = bz * CONVOLUTION3D_CUDA_WINOGRAD_TILE;
#pragma unroll
    for (int z = 0; z < 2; z++)
    {
        const int oz = z0 + z;
        if (oz >= outd)
            continue;
#pragma unroll
        for (int y = 0; y < 2; y++)
        {
            const int oy = y0 + y;
            if (oy >= outh)
                continue;
#pragma unroll
            for (int x = 0; x < 2; x++)
            {
                const int ox = x0 + x;
                if (ox < outw)
                {
                    convolution3d_store(outptr[((size_t)oz * outh + oy) * outw + ox],
                                        convolution3d_cuda_activation(values[z][y][x] + b, activation_type, param0, param1), bf16);
                }
            }
        }
    }
}

static bool convolution3d_use_3x3_gather(int kw, int kh, int kd, int dw, int dh, int dd, int inch)
{
    return kw == 3 && kh == 3 && (kd == 1 || kd == 3) && dw == 1 && dh == 1 && dd == 1 && inch <= 65535;
}

// Each lane gathers one 3x3 plane of a receptive field. Adjacent lanes
// write consecutive positions in each of the nine rows consumed by cuBLAS.
template<typename T>
static __global__ void convolution3d_im2col_3x3_kernel(
    const T* __restrict__ input, T* __restrict__ col,
    int w, int h, int d, size_t in_cstep, int outw, int outh,
    int sw, int sh, int sd, int left, int top, int front,
    float pad_value, bool bf16, int n0, int ntile)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= ntile)
        return;

    // Decode the global position, but index the temporary matrix locally.
    const unsigned spatial = n0 + n;
    const unsigned row = spatial / outw;
    const int x = (int)(spatial % outw) * sw - left;
    const int y = (int)(row % outh) * sh - top;
    const int z = (int)(row / outh) * sd - front + (int)blockIdx.z;
    const T* src = input + blockIdx.y * in_cstep;
    const unsigned k = (blockIdx.y * gridDim.z + blockIdx.z) * 9;
    T* dst = col + (size_t)k * ntile + n;
    T pad;
    convolution3d_store(pad, pad_value, bf16);

#pragma unroll
    for (int ky = 0; ky < 3; ky++)
    {
        const int iy = y + ky;
        const bool valid_row = (unsigned)z < (unsigned)d && (unsigned)iy < (unsigned)h;
#pragma unroll
        for (int kx = 0; kx < 3; kx++)
        {
            const int ix = x + kx;
            T value = pad;
            if (valid_row && (unsigned)ix < (unsigned)w)
                value = src[((size_t)z * h + iy) * w + ix];
            dst[(ky * 3 + kx) * ntile] = value;
        }
    }
}

__global__ void convolution3d_im2col_kernel(
    const float* input,
    float* col,
    int inw,
    int inh,
    int ind,
    int inch,
    int in_cstep,
    int outw,
    int outh,
    int outd,
    int kernel_w,
    int kernel_h,
    int kernel_d,
    int stride_w,
    int stride_h,
    int stride_d,
    int dilation_w,
    int dilation_h,
    int dilation_d,
    int pad_left,
    int pad_top,
    int pad_front,
    int n0,
    int ntile,
    int K,
    float pad_value)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)K * ntile;
    if (index >= total)
        return;

    const int k = (int)(index / ntile);
    const int n = (int)(index - (size_t)k * ntile);

    int tmp = n0 + n;
    const int ow = tmp % outw;
    tmp /= outw;
    const int oh = tmp % outh;
    const int od = tmp / outh;

    const int maxk = kernel_w * kernel_h * kernel_d;
    const int ic = k / maxk;
    tmp = k - ic * maxk;
    const int kx = tmp % kernel_w;
    tmp /= kernel_w;
    const int ky = tmp % kernel_h;
    const int kz = tmp / kernel_h;

    const int iw = ow * stride_w + kx * dilation_w - pad_left;
    const int ih = oh * stride_h + ky * dilation_h - pad_top;
    const int id = od * stride_d + kz * dilation_d - pad_front;

    float v = pad_value;
    if ((unsigned)ic < (unsigned)inch && (unsigned)id < (unsigned)ind && (unsigned)ih < (unsigned)inh && (unsigned)iw < (unsigned)inw)
    {
        v = input[(size_t)ic * in_cstep + ((size_t)id * inh + ih) * inw + iw];
    }

    col[(size_t)k * ntile + n] = v;
}

__global__ void convolution3d_im2col_3x3x3_kernel(
    const float* input,
    float* col,
    int inw,
    int inh,
    int ind,
    int inch,
    int in_cstep,
    int outw,
    int outh,
    int outd,
    int pad_left,
    int pad_top,
    int pad_front,
    int n0,
    int ntile,
    int K,
    float pad_value)
{
    const int k = blockIdx.y;
    if (k >= K)
        return;

    const int n = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (n >= ntile)
        return;

    const int spatial = n0 + n;
    int tmp = spatial;
    int ow = tmp % outw;
    tmp /= outw;
    int oh = tmp % outh;
    int od = tmp / outh;

    const int ic = k / 27;
    tmp = k - ic * 27;
    const int kz = tmp / 9;
    tmp -= kz * 9;
    const int ky = tmp / 3;
    const int kx = tmp - ky * 3;

    float values[8];
#pragma unroll
    for (int t = 0; t < 8; t++)
    {
        float v = pad_value;
        if (n + t < ntile)
        {
            const int iw = ow + kx - pad_left;
            const int ih = oh + ky - pad_top;
            const int id = od + kz - pad_front;
            if ((unsigned)ic < (unsigned)inch && (unsigned)id < (unsigned)ind && (unsigned)ih < (unsigned)inh && (unsigned)iw < (unsigned)inw)
            {
                v = input[(size_t)ic * in_cstep + ((size_t)id * inh + ih) * inw + iw];
            }
        }
        values[t] = v;

        ow++;
        if (ow == outw)
        {
            ow = 0;
            oh++;
            if (oh == outh)
            {
                oh = 0;
                od++;
            }
        }
    }

    float* outptr = col + (size_t)k * ntile + n;
    if ((ntile & 3) == 0 && n + 7 < ntile)
    {
        reinterpret_cast<float4*>(outptr)[0] = make_float4(values[0], values[1], values[2], values[3]);
        reinterpret_cast<float4*>(outptr)[1] = make_float4(values[4], values[5], values[6], values[7]);
    }
    else
    {
#pragma unroll
        for (int t = 0; t < 8; t++)
        {
            if (n + t < ntile)
                outptr[t] = values[t];
        }
    }
}

template<bool BF16>
static __device__ __forceinline__ float4 convolution3d_load4(const float* src)
{
    return *reinterpret_cast<const float4*>(src);
}

template<bool BF16>
static __device__ __forceinline__ float4 convolution3d_load4(const unsigned short* src)
{
    const ushort4 v = *reinterpret_cast<const ushort4*>(src);
    return make_float4(unpack16(v.x, BF16), unpack16(v.y, BF16), unpack16(v.z, BF16), unpack16(v.w, BF16));
}

template<bool BF16>
static __device__ __forceinline__ void convolution3d_store4(float* dst, float4 v)
{
    *reinterpret_cast<float4*>(dst) = v;
}

template<bool BF16>
static __device__ __forceinline__ void convolution3d_store4(unsigned short* dst, float4 v)
{
    *reinterpret_cast<ushort4*>(dst) = make_ushort4(pack16(v.x, BF16), pack16(v.y, BF16), pack16(v.z, BF16), pack16(v.w, BF16));
}

// Each block projects 64 spatial positions to 32 channels. Convert narrow
// tiles once on the way to shared memory. All products and sums stay FP32.
template<bool Final, bool BF16 = false, typename T = float>
static __global__ void convolution3d_projection_kernel(const T* input, const T* weights, const float* bias,
                                                T* output, int spatial, int inch, int outch,
                                                int in_step, int out_step, int activation, float p0, float p1)
{
    __shared__ float4 src[8][16];
    __shared__ __align__(16) float filter[32][8];
    const int x = blockIdx.x * 64 + threadIdx.x * 4;
    const int oc = blockIdx.y * 32 + threadIdx.y;
    const int tid = threadIdx.y * 16 + threadIdx.x;
    input += (size_t)blockIdx.z * inch * in_step;
    weights += (size_t)blockIdx.z * outch * inch;
    output += (size_t)blockIdx.z * outch * out_step;
    float4 sums[4] = {};
    for (int k = 0; k < inch; k += 8)
    {
        src[threadIdx.y][threadIdx.x] = x < spatial
            ? convolution3d_load4<BF16>(input + (size_t)(k + threadIdx.y) * in_step + x) : make_float4(0, 0, 0, 0);
        if (tid < 64)
        {
            const int channel = blockIdx.y * 32 + tid / 2;
            const int offset = (tid % 2) * 4;
            *(float4*)&filter[tid / 2][offset] = convolution3d_load4<BF16>(weights + (size_t)channel * inch + k + offset);
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 8; j++)
        {
            const float4 v = src[j][threadIdx.x];
#pragma unroll
            for (int i = 0; i < 4; i++)
            {
                const float f = filter[threadIdx.y + 8 * i][j];
                sums[i].x = fmaf(v.x, f, sums[i].x);
                sums[i].y = fmaf(v.y, f, sums[i].y);
                sums[i].z = fmaf(v.z, f, sums[i].z);
                sums[i].w = fmaf(v.w, f, sums[i].w);
            }
        }
        __syncthreads();
    }
    if (x >= spatial)
        return;
#pragma unroll
    for (int i = 0; i < 4; i++)
    {
        if (Final)
        {
            const float b = bias ? bias[oc + i * 8] : 0.f;
            sums[i].x = convolution3d_cuda_activation(sums[i].x + b, activation, p0, p1);
            sums[i].y = convolution3d_cuda_activation(sums[i].y + b, activation, p0, p1);
            sums[i].z = convolution3d_cuda_activation(sums[i].z + b, activation, p0, p1);
            sums[i].w = convolution3d_cuda_activation(sums[i].w + b, activation, p0, p1);
        }
        convolution3d_store4<BF16>(output + (size_t)(oc + i * 8) * out_step + x, sums[i]);
    }
}

__global__ void convolution3d_bias_activation_kernel(
    float* output,
    const float* bias,
    int outch,
    int outsize,
    int out_cstep,
    int bias_term,
    int activation_type,
    float param0,
    float param1)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)outch * outsize;
    if (index >= total)
        return;

    const int oc = (int)(index / outsize);
    const int spatial = (int)(index - (size_t)oc * outsize);
    float* p = output + (size_t)oc * out_cstep + spatial;

    float v = *p;
    if (bias_term)
        v += bias[oc];

    *p = convolution3d_cuda_activation(v, activation_type, param0, param1);
}

// A warp covers 32 adjacent output positions. Each input patch is used
// for several output filters before reducing the channel partitions.
template<typename T, bool BF16, int Filters>
static __global__ void convolution3d_downsample_kernel(const T* __restrict__ in, const T* __restrict__ weight, const float* bias, T* __restrict__ out,
                                                       int w, int h, int d, int channels, size_t in_step, int ow, int oh,
                                                       int count, size_t out_step, int left, int top, int front, float pad,
                                                       int activation, float p0, float p1)
{
    constexpr int Warps = 8;
    __shared__ float partial[Filters][Warps][32];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int n = blockIdx.x * 32 + lane;
    const int oc = blockIdx.y * Filters;
    const int row = n / ow;
    const int x = (n - row * ow) * 2 - left;
    const int z = row / oh;
    const int y = (row - z * oh) * 2 - top;
    const int z0 = z * 2 - front;
    float sum[Filters] = {};
    for (int q = warp; q < channels && n < count; q += Warps)
    {
        const T* input = in + (size_t)q * in_step;
        const T* filter = weight + ((size_t)oc * channels + q) * 27;
#pragma unroll
        for (int kz = 0; kz < 3; kz++)
        {
#pragma unroll
            for (int ky = 0; ky < 3; ky++)
            {
                const bool valid = (unsigned)(z0 + kz) < (unsigned)d && (unsigned)(y + ky) < (unsigned)h;
#pragma unroll
                for (int kx = 0; kx < 3; kx++)
                {
                    const int k = (kz * 3 + ky) * 3 + kx;
                    const float v = valid && (unsigned)(x + kx) < (unsigned)w
                        ? convolution3d_load(input[((z0 + kz) * h + (y + ky)) * w + (x + kx)], BF16) : pad;
#pragma unroll
                    for (int f = 0; f < Filters; f++)
                    {
                        const float b = convolution3d_load(filter[f * channels * 27 + k], BF16);
                        sum[f] = fmaf(v, b, sum[f]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int f = 0; f < Filters; f++)
        partial[f][warp][lane] = sum[f];
    __syncthreads();
    if (warp < Filters && n < count)
    {
        const int c = oc + warp;
        float value = bias ? bias[c] : 0.f;
#pragma unroll
        for (int i = 0; i < Warps; i++)
            value += partial[warp][i][lane];
        convolution3d_store(out[(size_t)c * out_step + n], convolution3d_cuda_activation(value, activation, p0, p1), BF16);
    }
}

// Limit the direct path to volumes whose spatial and channel reductions fit
// a small grid. Larger problems continue to use tiled im2col and cuBLAS.
static bool convolution3d_use_downsample(int channels, int outputs, int count)
{
    return outputs % 4 == 0 && outputs <= 64 && channels <= 64 && count <= 1024 &&
           count * channels <= 20480 && count * outputs <= 32768;
}

// Small reductions do not amortize im2col and a separate GEMM launch.
__global__ void convolution3d_small_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int inw, int inh, int ind, int inch, int in_cstep,
    int outw, int outh, int outsize, int out_cstep,
    int kw, int kh, int kd, int sw, int sh, int sd, int dw, int dh, int dd,
    int left, int top, int front, float pad, int activation_type, float param0, float param1)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= outsize)
        return;
    const int oc = blockIdx.y;
    const int row = n / outw;
    const int z0 = (row / outh) * sd - front;
    const int y0 = (row % outh) * sh - top;
    const int x0 = (n % outw) * sw - left;
    const int maxk = kw * kh * kd;
    const float* filter = weight + (size_t)oc * inch * maxk;
    float sum = bias ? bias[oc] : 0.f;
    for (int kz = 0; kz < kd; kz++)
    {
        const int iz = z0 + kz * dd;
        for (int ky = 0; ky < kh; ky++)
        {
            const int iy = y0 + ky * dh;
            for (int kx = 0; kx < kw; kx++)
            {
                const int ix = x0 + kx * dw;
                const bool inside = (unsigned)ix < (unsigned)inw && (unsigned)iy < (unsigned)inh &&
                                    (unsigned)iz < (unsigned)ind;
                const size_t pos = inside ? ((size_t)iz * inh + iy) * inw + ix : 0;
                const int k = (kz * kh + ky) * kw + kx;
                for (int q = 0; q < inch; q++)
                    sum += (inside ? input[(size_t)q * in_cstep + pos] : pad) * filter[q * maxk + k];
            }
        }
    }
    output[(size_t)oc * out_cstep + n] = convolution3d_cuda_activation(sum, activation_type, param0, param1);
}

// A shallow spatial convolution can fuse patch gathering, bias and activation.
__global__ void convolution3d_planar_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int inw, int inch, int in_cstep, int outw, int outsize, int out_cstep,
    int activation_type, float param0, float param1)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= outsize)
        return;

    const int oc = blockIdx.y;
    const int y = n / outw;
    const int x = n - y * outw;
    const float* pixel = input + (size_t)(2 * y) * inw + 2 * x;
    const float* filter = weight + (size_t)oc * inch * 9;
    float sum = bias ? bias[oc] : 0.f;
    for (int q = 0; q < inch; q++)
    {
#pragma unroll
        for (int ky = 0; ky < 3; ky++)
        {
#pragma unroll
            for (int kx = 0; kx < 3; kx++)
                sum += pixel[ky * inw + kx] * filter[ky * 3 + kx];
        }
        pixel += in_cstep;
        filter += 9;
    }
    output[(size_t)oc * out_cstep + n] = convolution3d_cuda_activation(sum, activation_type, param0, param1);
}

#define CONVOLUTION3D_CUDA_DIRECT_TILE 4
#define CONVOLUTION3D_CUDA_DIRECT_PATCH 6
#define CONVOLUTION3D_CUDA_DIRECT_OUTCH 4

template<typename T>
__global__ void convolution3d_direct_3x3x3_kernel(
    const T* input,
    const T* weight,
    const float* bias,
    T* output,
    int inw,
    int inh,
    int ind,
    int inch,
    int in_cstep,
    int outw,
    int outh,
    int outd,
    int outch,
    int out_cstep,
    int pad_left,
    int pad_top,
    int pad_front,
    int bias_term,
    int activation_type,
    float param0,
    float param1,
    float pad_value,
    bool bf16)
{
    __shared__ float shared_input[CONVOLUTION3D_CUDA_DIRECT_PATCH * CONVOLUTION3D_CUDA_DIRECT_PATCH * CONVOLUTION3D_CUDA_DIRECT_PATCH];
    __shared__ float shared_weight[CONVOLUTION3D_CUDA_DIRECT_OUTCH * 27];

    const int spatial_thread = threadIdx.x & 63;
    const int local_outch = threadIdx.x >> 6;
    const int lx = spatial_thread & 3;
    const int ly = (spatial_thread >> 2) & 3;
    const int lz = spatial_thread >> 4;

    const int height_tiles = (outh + CONVOLUTION3D_CUDA_DIRECT_TILE - 1) / CONVOLUTION3D_CUDA_DIRECT_TILE;
    const int outch_start = (blockIdx.y / height_tiles) * CONVOLUTION3D_CUDA_DIRECT_OUTCH;
    const int tile_y_index = blockIdx.y % height_tiles;
    const int oc = outch_start + local_outch;
    const int ox = blockIdx.x * CONVOLUTION3D_CUDA_DIRECT_TILE + lx;
    const int oy = tile_y_index * CONVOLUTION3D_CUDA_DIRECT_TILE + ly;
    const int oz = blockIdx.z * CONVOLUTION3D_CUDA_DIRECT_TILE + lz;

    const int tile_x = blockIdx.x * CONVOLUTION3D_CUDA_DIRECT_TILE - pad_left;
    const int tile_y = tile_y_index * CONVOLUTION3D_CUDA_DIRECT_TILE - pad_top;
    const int tile_z = blockIdx.z * CONVOLUTION3D_CUDA_DIRECT_TILE - pad_front;

    const int patch_size = CONVOLUTION3D_CUDA_DIRECT_PATCH * CONVOLUTION3D_CUDA_DIRECT_PATCH * CONVOLUTION3D_CUDA_DIRECT_PATCH;
    const int weight_size = CONVOLUTION3D_CUDA_DIRECT_OUTCH * 27;
    const int K = inch * 27;

    float sum = bias_term && oc < outch ? bias[oc] : 0.f;
    const bool valid_output = oc < outch && ox < outw && oy < outh && oz < outd;

    for (int q = 0; q < inch; q++)
    {
        for (int index = threadIdx.x; index < patch_size; index += blockDim.x)
        {
            int tmp = index;
            const int sx = tmp % CONVOLUTION3D_CUDA_DIRECT_PATCH;
            tmp /= CONVOLUTION3D_CUDA_DIRECT_PATCH;
            const int sy = tmp % CONVOLUTION3D_CUDA_DIRECT_PATCH;
            const int sz = tmp / CONVOLUTION3D_CUDA_DIRECT_PATCH;

            const int ix = tile_x + sx;
            const int iy = tile_y + sy;
            const int iz = tile_z + sz;
            float v = pad_value;
            if ((unsigned)ix < (unsigned)inw && (unsigned)iy < (unsigned)inh && (unsigned)iz < (unsigned)ind)
            {
                v = convolution3d_load(input[(size_t)q * in_cstep + ((size_t)iz * inh + iy) * inw + ix], bf16);
            }
            shared_input[index] = v;
        }

        for (int index = threadIdx.x; index < weight_size; index += blockDim.x)
        {
            const int co = index / 27;
            const int k = index - co * 27;
            const int global_oc = outch_start + co;
            shared_weight[index] = global_oc < outch ? convolution3d_load(weight[(size_t)global_oc * K + (size_t)q * 27 + k], bf16) : 0.f;
        }
        __syncthreads();

        if (valid_output)
        {
#pragma unroll
            for (int kz = 0; kz < 3; kz++)
            {
#pragma unroll
                for (int ky = 0; ky < 3; ky++)
                {
#pragma unroll
                    for (int kx = 0; kx < 3; kx++)
                    {
                        const int input_index =
                            ((lz + kz) * CONVOLUTION3D_CUDA_DIRECT_PATCH + (ly + ky)) * CONVOLUTION3D_CUDA_DIRECT_PATCH + (lx + kx);
                        const int weight_index = local_outch * 27 + (kz * 3 + ky) * 3 + kx;
                        sum += shared_input[input_index] * shared_weight[weight_index];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (valid_output)
    {
        T* outptr = output + (size_t)oc * out_cstep + ((size_t)oz * outh + oy) * outw + ox;
        convolution3d_store(*outptr, convolution3d_cuda_activation(sum, activation_type, param0, param1), bf16);
    }
}

// Return 1 if the working set or grid requires tiled im2col instead.
template<typename T>
static int convolution3d_3x3x3(cudaStream_t stream, cudaEvent_t& weight_ready, Mutex& winograd_mutex,
                               const CudaMat& input_blob, const CudaMat& weight_blob, const CudaMat& bias,
                              CudaMat& output_blob, CudaMat& workspace_blob, CudaMat& weight_winograd_blob,
                              cublasHandle_t cublas_handle, int input_pad_left, int input_pad_top, int input_pad_front,
                              float pad_value, int activation_type, float param0, float param1, CudaCompute& cmd, const Option& opt)
{
    const int inw = input_blob.w, inh = input_blob.h, ind = input_blob.d, inch = input_blob.c;
    const int outw = output_blob.w, outh = output_blob.h, outd = output_blob.d, num_output = output_blob.c;
    const int in_cstep = (int)input_blob.cstep, out_cstep = (int)output_blob.cstep;
    const int K = inch * 27;
    const int bias_term = !bias.empty();
    const bool narrow = sizeof(T) == 2u;
    const bool bf16 = narrow && opt.use_bf16_storage;
    const float alpha = 1.f, beta = 0.f;

    if (inch >= 16 && num_output >= 16)
    {
        const int block_w = (outw + CONVOLUTION3D_CUDA_WINOGRAD_TILE - 1) / CONVOLUTION3D_CUDA_WINOGRAD_TILE;
        const int block_h = (outh + CONVOLUTION3D_CUDA_WINOGRAD_TILE - 1) / CONVOLUTION3D_CUDA_WINOGRAD_TILE;
        const int block_d = (outd + CONVOLUTION3D_CUDA_WINOGRAD_TILE - 1) / CONVOLUTION3D_CUDA_WINOGRAD_TILE;
        const int block_count = block_w * block_h * block_d;
        const size_t input_transform_size = (size_t)CONVOLUTION3D_CUDA_WINOGRAD_TRANSFORM * inch * block_count;
        // Full panels and four-channel reductions preserve the base alignment
        // of every quad, including the narrow filter scratch offset.
        const bool project_x = inch <= 32 && inch % 4 == 0 && num_output <= 64 && num_output % 16 == 0 &&
                               block_count % 32 == 0 && block_count <= 1024;
        const size_t output_transform_size = (size_t)CONVOLUTION3D_CUDA_WINOGRAD_TRANSFORM * num_output * block_count / (project_x ? 2 : 1);
        const size_t weight_transform_size = (size_t)CONVOLUTION3D_CUDA_WINOGRAD_TRANSFORM * num_output * inch;
        // Do not cache a second filter format for FP16/BF16. Recompute
        // the FP32 transform in bounded scratch shared with the activations.
        const size_t scratch_size = input_transform_size + output_transform_size + (narrow ? weight_transform_size : 0);
        if (winograd_fits(weight_transform_size, input_transform_size, output_transform_size) &&
            (!narrow || scratch_size <= 16u * 1024u * 1024u / sizeof(float)))
        {
            if (workspace_blob.empty() || workspace_blob.total() < (int)scratch_size)
                workspace_blob.create((int)scratch_size, sizeof(float), opt.workspace_cudaallocator);
            if (workspace_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  Winograd workspace allocation failed");
                return -100;
            }

            float* transformed_input = static_cast<float*>(workspace_blob.gpu_data);
            // Only the FP32 transform is shared across commands. Keep the lock
            // around its publication, leaving the rest of each forward independent.
            std::unique_lock<Mutex> guard(winograd_mutex, std::defer_lock);
            if (!narrow)
                guard.lock();
            float* transformed_weight;
            if (narrow)
            {
                transformed_weight = transformed_input + input_transform_size + output_transform_size;
            }
            else
            {
                const auto transform = [stream, num_output, inch, &weight_blob](float* dst) -> int {
                    const int threads_per_block = 128;
                    const int blocks_per_grid = (num_output * inch - 1) / threads_per_block + 1;
                    convolution3d_winograd_weight_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                        static_cast<const float*>(weight_blob.gpu_data), dst, inch, num_output);
                    return convolution3d_check_launch();
                };
                if (weight_winograd_blob.empty() || weight_winograd_blob.total() < (int)weight_transform_size)
                {
                    if (!weight_ready)
                    {
                        const cudaError_t err = cudaEventCreateWithFlags(&weight_ready, cudaEventDisableTiming);
                        if (err != cudaSuccess)
                        {
                            NCNN_LOGE("  *  CUDA Convolution3D forward failed  cudaEventCreateWithFlags failed  %s", cudaGetErrorString(err));
                            return -1;
                        }
                    }
                    const auto initialize = [&weight_winograd_blob, weight_transform_size, transform, weight_ready, stream]() -> int {
                        // A finalized model allocator cannot be extended during forward.
                        CudaMat transformed;
                        transformed.create((int)weight_transform_size, sizeof(float));
                        if (transformed.empty())
                        {
                            const cudaError_t err = cudaGetLastError();
                            if (err == cudaSuccess || err == cudaErrorMemoryAllocation)
                                return 1;
                            NCNN_LOGE("  *  CUDA Convolution3D forward failed  Winograd filter allocation failed  %s", cudaGetErrorString(err));
                            return -1;
                        }
                        if (transform(static_cast<float*>(transformed.gpu_data)) != 0)
                            return -1;
                        const cudaError_t err = cudaEventRecord(weight_ready, stream);
                        if (err != cudaSuccess)
                        {
                            NCNN_LOGE("  *  CUDA Convolution3D forward failed  cudaEventRecord failed  %s", cudaGetErrorString(err));
                            return -1;
                        }
                        weight_winograd_blob = transformed;
                        return 0;
                    };
                    if (cmd.defer_initialization([&weight_winograd_blob, &winograd_mutex, weight_transform_size, initialize]() -> int {
                            MutexLockGuard init_guard(winograd_mutex);
                            if (!weight_winograd_blob.empty() && weight_winograd_blob.total() >= (int)weight_transform_size)
                                return 0;
                            return initialize();
                        }))
                        return 0;

                    const int init_ret = initialize();
                    if (init_ret != 0)
                        return init_ret;
                }
                else
                {
                    const int wait_ret = cmd.wait_for_event(weight_ready);
                    if (wait_ret != 0)
                    {
                        NCNN_LOGE("  *  CUDA Convolution3D forward failed  wait_for_event returned %d", wait_ret);
                        return wait_ret;
                    }
                }
                transformed_weight = static_cast<float*>(weight_winograd_blob.gpu_data);
                guard.unlock();
            }

            float* transformed_output = transformed_input + input_transform_size;
            const int total = inch * block_count + (narrow ? inch * num_output : 0);
            const int threads = 256;
            convolution3d_winograd_input_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
                (const T*)input_blob.gpu_data,
                transformed_input,
                inw, inh, ind, inch, in_cstep,
                block_w, block_h, block_d, block_count,
                input_pad_left, input_pad_top, input_pad_front,
                pad_value, bf16, static_cast<const T*>(weight_blob.gpu_data), transformed_weight, num_output);
            if (convolution3d_check_launch() != 0)
                return -1;

            if (project_x)
            {
                const dim3 threads_per_block(8, 4, 4);
                const dim3 blocks_per_grid(block_count / 32, num_output / 16, 16);
                // Custom scratch may have only scalar alignment. Keep the same
                // transform layout and workspace budget in both cases.
                const bool scalar = opt.workspace_cudaallocator && opt.workspace_cudaallocator->type == CudaAllocator::Custom &&
                                    reinterpret_cast<size_t>(transformed_input) % 16 != 0;
                auto project_kernel = scalar ? convolution3d_winograd_project_x_kernel<alignof(float)> : convolution3d_winograd_project_x_kernel<16>;
                project_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    transformed_input, transformed_weight, transformed_output, inch, num_output, block_count);
                if (convolution3d_check_launch() != 0)
                    return -1;
            }
            else if (inch % 8 == 0 && num_output % 32 == 0 && num_output >= 64 && num_output / 32 <= 65535 && block_count % 4 == 0 && block_count <= 256
                     && ((size_t)transformed_input | (size_t)transformed_weight | (size_t)transformed_output) % alignof(float4) == 0)
            {
                const dim3 grid((block_count + 63) / 64, num_output / 32, CONVOLUTION3D_CUDA_WINOGRAD_TRANSFORM);
                convolution3d_projection_kernel<false><<<grid, dim3(16, 8), 0, stream>>>(
                    transformed_input, transformed_weight, 0, transformed_output,
                    block_count, inch, num_output, block_count, block_count, 0, 0.f, 0.f);
                if (convolution3d_check_launch() != 0)
                    return -1;
            }
            else
            {
                const cublasStatus_t status = cublasSgemmStridedBatched(
                                                  cublas_handle,
                                                  CUBLAS_OP_N, CUBLAS_OP_N,
                                                  block_count, num_output, inch,
                                                  &alpha,
                                                  transformed_input,
                                                  block_count,
                                                  (long long)block_count * inch,
                                                  transformed_weight,
                                                  inch,
                                                  (long long)inch * num_output,
                                                  &beta,
                                                  transformed_output,
                                                  block_count,
                                                  (long long)block_count * num_output,
                                                  CONVOLUTION3D_CUDA_WINOGRAD_TRANSFORM);
                if (status != CUBLAS_STATUS_SUCCESS)
                {
                    NCNN_LOGE("  *  CUDA Convolution3D forward failed  Winograd cublasSgemmStridedBatched status=%d", (int)status);
                    return -233;
                }
            }

            const int output_total = num_output * block_count;
            auto output_kernel = project_x ? convolution3d_winograd_output_kernel<T, true> : convolution3d_winograd_output_kernel<T, false>;
            output_kernel<<<(output_total + threads - 1) / threads, threads, 0, stream>>>(
                transformed_output,
                bias_term ? static_cast<const float*>(bias.gpu_data) : 0,
                (T*)output_blob.gpu_data,
                outw, outh, outd, num_output, out_cstep,
                block_w, block_h, block_d, block_count,
                bias_term, activation_type, param0, param1, bf16);
            if (convolution3d_check_launch() != 0)
                return -1;

            return 0;
        }
    }

    if (K <= 512 &&
        (outd - 1) / CONVOLUTION3D_CUDA_DIRECT_TILE < 65535 &&
        ((outh - 1) / CONVOLUTION3D_CUDA_DIRECT_TILE + 1) <=
            65535 / ((num_output - 1) / CONVOLUTION3D_CUDA_DIRECT_OUTCH + 1))
    {
        const int width_tiles = (outw + CONVOLUTION3D_CUDA_DIRECT_TILE - 1) / CONVOLUTION3D_CUDA_DIRECT_TILE;
        const int height_tiles = (outh + CONVOLUTION3D_CUDA_DIRECT_TILE - 1) / CONVOLUTION3D_CUDA_DIRECT_TILE;
        const int depth_tiles = (outd + CONVOLUTION3D_CUDA_DIRECT_TILE - 1) / CONVOLUTION3D_CUDA_DIRECT_TILE;
        const int outch_blocks = (num_output + CONVOLUTION3D_CUDA_DIRECT_OUTCH - 1) / CONVOLUTION3D_CUDA_DIRECT_OUTCH;
        const dim3 direct_grid(
            width_tiles,
            height_tiles * outch_blocks,
            depth_tiles);
        convolution3d_direct_3x3x3_kernel<<<direct_grid, 256, 0, stream>>>(
            (const T*)input_blob.gpu_data,
            static_cast<const T*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias.gpu_data) : 0,
            (T*)output_blob.gpu_data,
            inw, inh, ind, inch, in_cstep,
            outw, outh, outd, num_output, out_cstep,
            input_pad_left, input_pad_top, input_pad_front,
            bias_term, activation_type, param0, param1,
            pad_value, bf16);
        if (convolution3d_check_launch() != 0)
            return -1;

        return 0;
    }
    return 1;
}

static int convolution3d_cuda_compute_output_size(
    int inw,
    int inh,
    int ind,
    int kernel_w,
    int kernel_h,
    int kernel_d,
    int stride_w,
    int stride_h,
    int stride_d,
    int dilation_w,
    int dilation_h,
    int dilation_d,
    int pad_left,
    int pad_right,
    int pad_top,
    int pad_bottom,
    int pad_front,
    int pad_behind,
    int& outw,
    int& outh,
    int& outd,
    int& effective_pad_left,
    int& effective_pad_top,
    int& effective_pad_front)
{
    const int kernel_extent_w = dilation_w * (kernel_w - 1) + 1;
    const int kernel_extent_h = dilation_h * (kernel_h - 1) + 1;
    const int kernel_extent_d = dilation_d * (kernel_d - 1) + 1;

    const int explicit_pad_left = pad_left > 0 ? pad_left : 0;
    const int explicit_pad_right = pad_right > 0 ? pad_right : 0;
    const int explicit_pad_top = pad_top > 0 ? pad_top : 0;
    const int explicit_pad_bottom = pad_bottom > 0 ? pad_bottom : 0;
    const int explicit_pad_front = pad_front > 0 ? pad_front : 0;
    const int explicit_pad_behind = pad_behind > 0 ? pad_behind : 0;

    effective_pad_left = explicit_pad_left;
    effective_pad_top = explicit_pad_top;
    effective_pad_front = explicit_pad_front;

    const bool same_upper = pad_left == -233 && pad_right == -233 && pad_top == -233 && pad_bottom == -233 && pad_front == -233 && pad_behind == -233;
    const bool same_lower = pad_left == -234 && pad_right == -234 && pad_top == -234 && pad_bottom == -234 && pad_front == -234 && pad_behind == -234;

    if (same_upper || same_lower)
    {
        int wpad = kernel_extent_w + (inw - 1) / stride_w * stride_w - inw;
        int hpad = kernel_extent_h + (inh - 1) / stride_h * stride_h - inh;
        int dpad = kernel_extent_d + (ind - 1) / stride_d * stride_d - ind;
        if (wpad < 0) wpad = 0;
        if (hpad < 0) hpad = 0;
        if (dpad < 0) dpad = 0;

        if (same_upper)
        {
            effective_pad_left = wpad / 2;
            effective_pad_top = hpad / 2;
        }
        else
        {
            effective_pad_left = wpad - wpad / 2;
            effective_pad_top = hpad - hpad / 2;
        }
        effective_pad_front = dpad / 2;

        outw = (inw + wpad - kernel_extent_w) / stride_w + 1;
        outh = (inh + hpad - kernel_extent_h) / stride_h + 1;
        outd = (ind + dpad - kernel_extent_d) / stride_d + 1;
    }
    else
    {
        outw = (inw + explicit_pad_left + explicit_pad_right - kernel_extent_w) / stride_w + 1;
        outh = (inh + explicit_pad_top + explicit_pad_bottom - kernel_extent_h) / stride_h + 1;
        outd = (ind + explicit_pad_front + explicit_pad_behind - kernel_extent_d) / stride_d + 1;
    }

    return outw > 0 && outh > 0 && outd > 0 ? 0 : -100;
}

int convolution3d_cuda_pack_weights(const Mat& weights, Mat& packed, bool bf16)
{
    packed.create(weights.w, (size_t)2u);
    if (packed.empty())
    {
        NCNN_LOGE("  *  CUDA Convolution3D forward failed  host filter allocation failed");
        return -100;
    }

    const float* src = weights;
    unsigned short* dst = packed;
    for (int i = 0; i < weights.w; ++i)
        dst[i] = bf16 ? float32_to_bfloat16(src[i]) : __half_as_ushort(__float2half_rn(src[i]));
    return 0;
}

struct Convolution3DGeometry16
{
    int w, h, d, outw, outh, n, k, outch;
    int kw, kh, kd, sw, sh, sd, dw, dh, dd, left, top, front;
    int input_step, output_step, weight_step;
    int activation;
    float pad, param0, param1;
};

template<typename T>
static __device__ __forceinline__ T sample16(const T* input, int pos, int k, const Convolution3DGeometry16& g, T pad)
{
    const int x = pos % g.outw * g.sw - g.left + k % g.kw * g.dw;
    const int y = pos / g.outw % g.outh * g.sh - g.top + k / g.kw % g.kh * g.dh;
    const int z = pos / (g.outw * g.outh) * g.sd - g.front + k / (g.kw * g.kh) % g.kd * g.dd;
    if ((unsigned)x >= (unsigned)g.w || (unsigned)y >= (unsigned)g.h || (unsigned)z >= (unsigned)g.d)
        return pad;
    const int ic = k / (g.kw * g.kh * g.kd);
    return input[(size_t)ic * g.input_step + ((size_t)z * g.h + y) * g.w + x];
}

static __global__ void convolution3d_im2col16_kernel(const unsigned short* in, unsigned short* cols, Convolution3DGeometry16 g, bool bf16, int start, int count)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count)
        return;
    const unsigned short pad = pack16(g.pad, bf16);
    for (int k = blockIdx.y; k < g.k; k += gridDim.y)
        cols[(size_t)k * count + pos] = sample16(in, start + pos, k, g, pad);
}

static __global__ void convolution3d_finish16_kernel(const float* sums, const float* bias, unsigned short* out, Convolution3DGeometry16 g, bool bf16, int start, int count)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= count)
        return;
    for (int oc = blockIdx.y; oc < g.outch; oc += gridDim.y)
    {
        const float v = sums[(size_t)oc * count + pos] + (bias ? bias[oc] : 0.f);
        out[(size_t)oc * g.output_step + start + pos] = pack16(convolution3d_cuda_activation(v, g.activation, g.param0, g.param1), bf16);
    }
}

template<bool BF16, bool HalfProduct, typename T, typename W>
static __global__ void convolution3d_direct16_kernel(const T* in, const W* weights, const float* bias, T* out, Convolution3DGeometry16 g)
{
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= g.n)
        return;
    T pad;
    convolution3d_store(pad, g.pad, BF16);
    for (int oc = blockIdx.y; oc < g.outch; oc += gridDim.y)
    {
        float sum = bias ? bias[oc] : 0.f;
        for (int k = 0; k < g.k; k++)
        {
            const float a = convolution3d_load(sample16(in, pos, k, g, pad), BF16);
            const size_t i = (size_t)oc * g.weight_step + k;
            const float b = convolution3d_load(weights[i], BF16);
            if (HalfProduct)
                sum += __half2float(__hmul(__float2half_rn(a), __float2half_rn(b)));
            else
                sum = fmaf(a, b, sum);
        }
        convolution3d_store(out[(size_t)oc * g.output_step + pos], convolution3d_cuda_activation(sum, g.activation, g.param0, g.param1), BF16);
    }
}

static int execute16(cudaStream_t stream, const CudaMat& input, const CudaMat& weights, const CudaMat& bias, CudaMat& output,
                     const Convolution3DGeometry16& g, cublasHandle_t handle, CudaMat& columns, CudaMat& sums, const Option& opt)
{
    const bool bf16 = opt.use_bf16_storage;
    const bool half_arithmetic = !bf16 && opt.use_fp16_arithmetic;
    const unsigned short* in = (const unsigned short*)input.gpu_data;
    unsigned short* out = (unsigned short*)output.gpu_data;
    const dim3 grid((g.n - 1) / 128 + 1, g.outch < 65535 ? g.outch : 65535);
    // Mixed inputs retain their original precision, including the output.
    // Decode only the narrow operand, without materializing a second filter.
    if (input.elemsize != weights.elemsize)
    {
        const float* b = (const float*)bias.gpu_data;
        if (input.elemsize == sizeof(float))
        {
            if (bf16)
                convolution3d_direct16_kernel<true, false><<<grid, 128, 0, stream>>>((const float*)in, (const unsigned short*)weights.gpu_data, b, (float*)out, g);
            else
                convolution3d_direct16_kernel<false, false><<<grid, 128, 0, stream>>>((const float*)in, (const unsigned short*)weights.gpu_data, b, (float*)out, g);
        }
        else if (bf16)
            convolution3d_direct16_kernel<true, false><<<grid, 128, 0, stream>>>(in, (const float*)weights.gpu_data, b, out, g);
        else
            convolution3d_direct16_kernel<false, false><<<grid, 128, 0, stream>>>(in, (const float*)weights.gpu_data, b, out, g);
        return convolution3d_check_launch();
    }

    if (!half_arithmetic && g.kw == 3 && g.kh == 3 && g.kd == 3 && g.sw == 2 && g.sh == 2 && g.sd == 2 &&
        g.dw == 1 && g.dh == 1 && g.dd == 1 && (size_t)g.w * g.h * g.d <= INT_MAX &&
        convolution3d_use_downsample(input.c, g.outch, g.n))
    {
        const float pad = bf16 ? bfloat16_to_float32(float32_to_bfloat16(g.pad)) : __half2float(__float2half_rn(g.pad));
        const dim3 threads_per_block(32, 8);
        const dim3 blocks_per_grid((g.n - 1) / 32 + 1, g.outch / 4);
        auto kernel = bf16 ? convolution3d_downsample_kernel<unsigned short, true, 4> : convolution3d_downsample_kernel<unsigned short, false, 4>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            in, static_cast<const unsigned short*>(weights.gpu_data), static_cast<const float*>(bias.gpu_data), out,
            g.w, g.h, g.d, input.c, input.cstep, g.outw, g.outh, g.n, output.cstep, g.left, g.top, g.front, pad, g.activation, g.param0, g.param1);
        return convolution3d_check_launch();
    }

    // Small convolutions can fuse bias and activation in one launch.
    if (handle && (size_t)g.n * g.k * g.outch >= 128 * 1024)
    {
        const bool pointwise = g.kw * g.kh * g.kd == 1 && g.sw == 1 && g.sh == 1 && g.sd == 1 &&
                               !g.left && !g.top && !g.front && g.outw == g.w && g.outh == g.h && g.n == g.w * g.h * g.d;
        // Fold bias, activation and the final conversion into the projection
        // for short channel reductions. A shifted view can change both pitches.
        if (pointwise && !half_arithmetic && g.k <= 128 && g.k % 8 == 0 && g.outch % 32 == 0 && g.outch / 32 <= 65535
            && (g.n | g.input_step | g.output_step) % 4 == 0 && ((size_t)in | (size_t)out) % alignof(ushort4) == 0)
        {
            const dim3 threads_per_block(16, 8);
            const dim3 blocks_per_grid((g.n - 1) / 64 + 1, g.outch / 32);
            auto kernel = bf16 ? convolution3d_projection_kernel<true, true, unsigned short> : convolution3d_projection_kernel<true, false, unsigned short>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                in, static_cast<const unsigned short*>(weights.gpu_data), static_cast<const float*>(bias.gpu_data), out,
                g.n, g.k, g.outch, g.input_step, g.output_step, g.activation, g.param0, g.param1);
            return convolution3d_check_launch();
        }
        // Bound im2col and accumulation scratch for long audio clips and video volumes.
        const size_t bytes_per_position = (pointwise ? 0u : (size_t)g.k * 2) + (size_t)g.outch * 4;
        // A pooled tile is shared across layers. Allow larger 3D panels to
        // amortize the gather, GEMM and epilogue without growing layer caches.
        const size_t workspace_limit = opt.workspace_cudaallocator && g.kd > 1 ? 8u * 1024 * 1024 : 2u * 1024 * 1024;
        const size_t capacity = workspace_limit / bytes_per_position;
        int tile = g.n;
        if (capacity < (size_t)tile)
            tile = capacity >= 128 ? (int)(capacity / 128 * 128) : capacity ? (int)capacity : 1;
        if (!pointwise && (columns.empty() || columns.w < g.k * tile))
            columns.create(g.k * tile, (size_t)2u, opt.workspace_cudaallocator);
        if (sums.empty() || sums.w < tile * g.outch)
            sums.create(tile * g.outch, sizeof(float), opt.workspace_cudaallocator);
        if ((!pointwise && columns.empty()) || sums.empty())
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  low-precision workspace allocation failed");
            return -100;
        }
        const float alpha = 1.f, beta = 0.f;
        const cudaDataType_t dtype = bf16 ? CUDA_R_16BF : CUDA_R_16F;
        const cublasComputeType_t compute = half_arithmetic || bf16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_PEDANTIC;
        const bool gather_3x3 = convolution3d_use_3x3_gather(g.kw, g.kh, g.kd, g.dw, g.dh, g.dd, input.c);
        for (int start = 0; start < g.n;)
        {
            const int count = tile < g.n - start ? tile : g.n - start;
            const dim3 blocks((count - 1) / 128 + 1, grid.y);
            if (!pointwise)
            {
                if (gather_3x3)
                {
                    const dim3 blocks_per_grid(blocks.x, input.c, g.kd);
                    convolution3d_im2col_3x3_kernel<<<blocks_per_grid, 128, 0, stream>>>(
                        in, (unsigned short*)columns.gpu_data, g.w, g.h, g.d, input.cstep, g.outw, g.outh,
                        g.sw, g.sh, g.sd, g.left, g.top, g.front, g.pad, bf16, start, count);
                }
                else
                {
                    const dim3 gather(blocks.x, g.k < 65535 ? g.k : 65535);
                    convolution3d_im2col16_kernel<<<gather, 128, 0, stream>>>(in, (unsigned short*)columns.gpu_data, g, bf16, start, count);
                }
                if (convolution3d_check_launch() != 0)
                    return -1;
            }
            const cublasStatus_t status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, count, g.outch, g.k,
                    &alpha, pointwise ? in + start : columns.gpu_data, dtype, pointwise ? g.input_step : count,
                    weights.gpu_data, dtype, g.weight_step, &beta, sums.gpu_data, CUDA_R_32F, count, compute, CUBLAS_GEMM_DEFAULT);
            if (status == CUBLAS_STATUS_ARCH_MISMATCH || status == CUBLAS_STATUS_NOT_SUPPORTED)
                break;
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  cublasGemmEx status=%d", (int)status);
                return -1;
            }
            convolution3d_finish16_kernel<<<blocks, 128, 0, stream>>>((const float*)sums.gpu_data, (const float*)bias.gpu_data,
                                                         out, g, bf16, start, count);
            if (convolution3d_check_launch() != 0)
                return -1;
            start += count;
            if (start == g.n)
                return 0;
        }
    }
    if (bf16)
        convolution3d_direct16_kernel<true, false><<<grid, 128, 0, stream>>>(in, (const unsigned short*)weights.gpu_data, (const float*)bias.gpu_data, out, g);
    else if (half_arithmetic)
        convolution3d_direct16_kernel<false, true><<<grid, 128, 0, stream>>>(in, (const unsigned short*)weights.gpu_data, (const float*)bias.gpu_data, out, g);
    else
        convolution3d_direct16_kernel<false, false><<<grid, 128, 0, stream>>>(in, (const unsigned short*)weights.gpu_data, (const float*)bias.gpu_data, out, g);
    return convolution3d_check_launch();
}

int Convolution3D_cuda::convolution3d_cuda_16bit(const CudaMat& in, CudaMat& out, CudaCompute& cmd, const Option& options) const
{
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas_handle = nullptr;
    const int bind_ret = convolution3d_bind_stream(cmd, cublas_handle, stream);
    if (bind_ret != 0)
        return bind_ret;
    Option opt = options;
    if (weight_storage != WeightFP32)
    {
        opt.use_bf16_storage = weight_storage == WeightBF16;
        opt.use_fp16_storage = weight_storage == WeightFP16;
    }
    if (!opt.workspace_cudaallocator)
        opt.workspace_cudaallocator = cmd.blob_allocator();
    if (in.empty() || in.dims != 4 || &in == &out || (!opt.use_bf16_storage && !opt.use_fp16_storage) ||
        weight_blob.empty() || (bias_term && bias_blob.empty()))
        return -1;
    const int k = weight_data_size / num_output;
    if ((int64_t)in.c * kernel_w * kernel_h * kernel_d != k)
        return -1;
    int ow, oh, od, left, top, front;
    if (convolution3d_cuda_compute_output_size(in.w, in.h, in.d, kernel_w, kernel_h, kernel_d,
            stride_w, stride_h, stride_d, dilation_w, dilation_h, dilation_d, pad_left, pad_right,
            pad_top, pad_bottom, pad_front, pad_behind, ow, oh, od, left, top, front))
        return -100;
    if (out.empty() || out.dims != 4 || out.w != ow || out.h != oh || out.d != od || out.c != num_output ||
        out.elemsize != in.elemsize || out.allocator != opt.blob_cudaallocator || !out.refcount || NCNN_XADD(out.refcount, 0) != 1)
        out.create(ow, oh, od, num_output, in.elemsize, opt.blob_cudaallocator);
    if (out.empty())
    {
        NCNN_LOGE("  *  CUDA Convolution3D forward failed  output allocation failed");
        return -100;
    }
    const Convolution3DGeometry16 g = {in.w, in.h, in.d, ow, oh, ow * oh * od, k, num_output, kernel_w, kernel_h, kernel_d,
        stride_w, stride_h, stride_d, dilation_w, dilation_h, dilation_d, left, top, front,
        (int)in.cstep, (int)out.cstep, k, activation_type, pad_value,
        activation_params.w > 0 ? activation_params[0] : 0.f, activation_params.w > 1 ? activation_params[1] : 0.f};
    CudaMat workspace;
    if (in.elemsize == 2u && weight_blob.elemsize == 2u && (opt.use_bf16_storage || !opt.use_fp16_arithmetic) &&
        kernel_w == 3 && kernel_h == 3 && kernel_d == 3 && stride_w == 1 && stride_h == 1 && stride_d == 1 &&
        dilation_w == 1 && dilation_h == 1 && dilation_d == 1)
    {
        const float pad = opt.use_bf16_storage ? bfloat16_to_float32(float32_to_bfloat16(pad_value)) : __half2float(__float2half_rn(pad_value));
        const int ret = convolution3d_3x3x3<unsigned short>(stream, weight_ready, winograd_mutex, in, weight_blob, bias_blob, out, workspace, weight_winograd_blob,
                                                           cublas_handle, left, top, front, pad,
                                                           activation_type, g.param0, g.param1, cmd, opt);
        if (ret <= 0)
            return ret;
    }

    CudaMat columns;
    return execute16(stream, in, weight_blob, bias_blob, out, g, cublas_handle, columns, workspace, opt);
}

int convolution3d_cuda(
    const CudaMat& input_blob,
    const CudaMat& weight_blob,
    const CudaMat& bias_blob,
    int num_output,
    int kernel_w,
    int kernel_h,
    int kernel_d,
    int dilation_w,
    int dilation_h,
    int dilation_d,
    int stride_w,
    int stride_h,
    int stride_d,
    int pad_left,
    int pad_right,
    int pad_top,
    int pad_bottom,
    int pad_front,
    int pad_behind,
    float pad_value,
    int bias_term,
    int activation_type,
    const Mat& activation_params,
    CudaMat& output_blob,
    CudaMat& weight_winograd_blob,
    cudaEvent_t& weight_ready,
    Mutex& winograd_mutex,
    CudaCompute& cmd,
    const Option& options)
{
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas_handle = nullptr;
    const int bind_ret = convolution3d_bind_stream(cmd, cublas_handle, stream);
    if (bind_ret != 0)
        return bind_ret;
    Option opt = options;
    if (!opt.workspace_cudaallocator)
        opt.workspace_cudaallocator = cmd.blob_allocator();
    CudaMat workspace_blob;
    if (input_blob.empty() || input_blob.dims != 4 || input_blob.elemsize != sizeof(float))
        return -100;
    if (weight_blob.empty() || weight_blob.elemsize != sizeof(float))
        return -100;
    if (bias_term && (bias_blob.empty() || bias_blob.elemsize != sizeof(float)))
        return -100;
    if (num_output <= 0 || kernel_w <= 0 || kernel_h <= 0 || kernel_d <= 0 ||
            dilation_w <= 0 || dilation_h <= 0 || dilation_d <= 0 ||
            stride_w <= 0 || stride_h <= 0 || stride_d <= 0)
        return -100;
    if ((activation_type == 3 || activation_type == 6) && activation_params.w < 2)
        return -100;

    const int inw = input_blob.w;
    const int inh = input_blob.h;
    const int ind = input_blob.d;
    const int inch = input_blob.c;
    const int in_cstep = (int)input_blob.cstep;
    const int maxk = kernel_w * kernel_h * kernel_d;
    const int K = inch * maxk;

    CudaMat empty_bias;
    const CudaMat& bias = bias_term ? bias_blob : empty_bias;

    int outw;
    int outh;
    int outd;
    int effective_pad_left;
    int effective_pad_top;
    int effective_pad_front;
    int ret = convolution3d_cuda_compute_output_size(
                  inw, inh, ind,
                  kernel_w, kernel_h, kernel_d,
                  stride_w, stride_h, stride_d,
                  dilation_w, dilation_h, dilation_d,
                  pad_left, pad_right, pad_top, pad_bottom, pad_front, pad_behind,
                  outw, outh, outd,
                  effective_pad_left, effective_pad_top, effective_pad_front);
    if (ret != 0)
        return ret;

    if (!output_blob.gpu_data || output_blob.dims != 4 || output_blob.w != outw || output_blob.h != outh || output_blob.d != outd ||
        output_blob.c != num_output || output_blob.elemsize != sizeof(float) || output_blob.allocator != opt.blob_cudaallocator ||
        !output_blob.refcount || NCNN_XADD(output_blob.refcount, 0) != 1)
    {
        output_blob.create(outw, outh, outd, num_output, sizeof(float), opt.blob_cudaallocator);
    }
    if (!output_blob.gpu_data)
    {
        NCNN_LOGE("  *  CUDA Convolution3D forward failed  output allocation failed");
        return -100;
    }
    const int outsize = outw * outh * outd;

    if (activation_type == 2 && activation_params.w < 1)
        return -100;

    float param0 = 0.f;
    float param1 = 0.f;
    if (activation_type == 2 || activation_type == 3 || activation_type == 6)
        param0 = activation_params[0];
    if (activation_type == 3 || activation_type == 6)
        param1 = activation_params[1];

    const float alpha = 1.f;
    const float beta = 0.f;
    const float* input = static_cast<const float*>(input_blob.gpu_data);
    float* output = static_cast<float*>(output_blob.gpu_data);
    const int out_cstep = (int)output_blob.cstep;

    const bool is_1x1x1s1d1 = kernel_w == 1 && kernel_h == 1 && kernel_d == 1 &&
                              stride_w == 1 && stride_h == 1 && stride_d == 1 &&
                              dilation_w == 1 && dilation_h == 1 && dilation_d == 1;
    const bool is_3x3x3s1d1 = kernel_w == 3 && kernel_h == 3 && kernel_d == 3 &&
                              stride_w == 1 && stride_h == 1 && stride_d == 1 &&
                              dilation_w == 1 && dilation_h == 1 && dilation_d == 1;
    const int input_pad_left = effective_pad_left > 0 ? effective_pad_left : 0;
    const int input_pad_top = effective_pad_top > 0 ? effective_pad_top : 0;
    const int input_pad_front = effective_pad_front > 0 ? effective_pad_front : 0;
    const bool no_padding = effective_pad_left == 0 && effective_pad_top == 0 && effective_pad_front == 0 &&
                            pad_right == 0 && pad_bottom == 0 && pad_behind == 0;

    if (ind == 1 && outd == 1 && kernel_w == 3 && kernel_h == 3 && kernel_d == 1 &&
            stride_w == 2 && stride_h == 2 && dilation_w == 1 && dilation_h == 1 &&
            inw >= 3 && inh >= 3 && no_padding && inch <= 32 && num_output <= 65535 && outsize <= 256)
    {
        const dim3 grid((outsize + 31) / 32, num_output);
        convolution3d_planar_kernel<<<grid, 32, 0, stream>>>(
            input, static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias.gpu_data) : 0, output,
            inw, inch, in_cstep, outw, outsize, out_cstep, activation_type, param0, param1);
        return convolution3d_check_launch();
    }

    const bool grouped_downsample = convolution3d_use_downsample(inch, num_output, outsize);
    if (kernel_w == 3 && kernel_h == 3 && kernel_d == 3 && stride_w == 2 && stride_h == 2 && stride_d == 2 &&
        dilation_w == 1 && dilation_h == 1 && dilation_d == 1 && (size_t)inw * inh * ind <= INT_MAX &&
        (grouped_downsample || (inch <= 8 && num_output <= 16 && outsize <= 512)))
    {
        const dim3 threads_per_block(32, 8);
        const dim3 blocks_per_grid((outsize - 1) / 32 + 1, num_output / (grouped_downsample ? 4 : 1));
        auto kernel = grouped_downsample ? convolution3d_downsample_kernel<float, false, 4> : convolution3d_downsample_kernel<float, false, 1>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            input, static_cast<const float*>(weight_blob.gpu_data), bias_term ? static_cast<const float*>(bias.gpu_data) : 0, output,
            inw, inh, ind, inch, input_blob.cstep, outw, outh, outsize, output_blob.cstep, effective_pad_left, effective_pad_top,
            effective_pad_front, pad_value, activation_type, param0, param1);
        return convolution3d_check_launch();
    }

    if (!is_1x1x1s1d1 && !is_3x3x3s1d1 && K <= 128 && outsize <= 1024 && num_output <= 16)
    {
        const dim3 grid((outsize + 31) / 32, num_output);
        convolution3d_small_kernel<<<grid, 32, 0, stream>>>(
            input, static_cast<const float*>(weight_blob.gpu_data),
            bias_term ? static_cast<const float*>(bias.gpu_data) : 0, output,
            inw, inh, ind, inch, in_cstep, outw, outh, outsize, out_cstep,
            kernel_w, kernel_h, kernel_d, stride_w, stride_h, stride_d, dilation_w, dilation_h, dilation_d,
            input_pad_left, input_pad_top, input_pad_front, pad_value, activation_type, param0, param1);
        const cudaError_t launch_status = cudaGetLastError();
        if (launch_status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  small kernel failed: %s", cudaGetErrorString(launch_status));
            return -1;
        }
        return 0;
    }

    if (is_3x3x3s1d1)
    {
        ret = convolution3d_3x3x3<float>(stream, weight_ready, winograd_mutex, input_blob, weight_blob, bias, output_blob, workspace_blob, weight_winograd_blob,
                                        cublas_handle, input_pad_left, input_pad_top, input_pad_front, pad_value,
                                        activation_type, param0, param1, cmd, opt);
        if (ret <= 0)
            return ret;
    }

    if (is_1x1x1s1d1 && no_padding)
    {
        if ((outsize | in_cstep | out_cstep) % 4 == 0 && inch % 8 == 0 && inch <= 64 && num_output % 32 == 0 && num_output / 32 <= 65535
            && ((size_t)input | (size_t)output) % alignof(float4) == 0)
        {
            const dim3 grid((outsize - 1) / 64 + 1, num_output / 32);
            convolution3d_projection_kernel<true><<<grid, dim3(16, 8), 0, stream>>>(
                input, (const float*)weight_blob.gpu_data, bias_term ? (const float*)bias.gpu_data : 0, output,
                outsize, inch, num_output, in_cstep, out_cstep, activation_type, param0, param1);
            return convolution3d_check_launch();
        }
        const cublasStatus_t status = cublasSgemm(
                                          cublas_handle,
                                          CUBLAS_OP_N, CUBLAS_OP_N,
                                          outsize, num_output, K,
                                          &alpha,
                                          input, in_cstep,
                                          static_cast<const float*>(weight_blob.gpu_data), K,
                                          &beta,
                                          output, out_cstep);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  cublasSgemm returned %d", (int)status);
            return -233;
        }
    }
    else
    {
        const size_t workspace_limit = 64u * 1024u * 1024u;
        size_t max_tile_size = workspace_limit / ((size_t)K * sizeof(float));
        if (max_tile_size == 0)
            max_tile_size = 1;
        if (max_tile_size > (size_t)outsize)
            max_tile_size = outsize;

        const size_t workspace_size = (size_t)K * max_tile_size;
        if (!workspace_blob.gpu_data || workspace_blob.elemsize != sizeof(float) || workspace_blob.total() < (int)workspace_size)
        {
            workspace_blob.release();
            workspace_blob.create((int)workspace_size, sizeof(float), opt.workspace_cudaallocator);
        }
        if (!workspace_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Convolution3D forward failed  im2col workspace allocation failed");
            return -100;
        }

        float* col = static_cast<float*>(workspace_blob.gpu_data);
        const int threads = 256;
        const bool gather_3x3 = convolution3d_use_3x3_gather(kernel_w, kernel_h, kernel_d, dilation_w, dilation_h, dilation_d, inch);
        for (int n0 = 0; n0 < outsize; n0 += (int)max_tile_size)
        {
            const int ntile = outsize - n0 < (int)max_tile_size ? outsize - n0 : (int)max_tile_size;
            const int total = K * ntile;

            if (is_3x3x3s1d1 && K <= 65535)
            {
                const int im2col_n = (ntile + 7) / 8;
                const dim3 im2col_grid((im2col_n + threads - 1) / threads, K, 1);
                convolution3d_im2col_3x3x3_kernel<<<im2col_grid, threads, 0, stream>>>(
                    input,
                    col,
                    inw, inh, ind, inch, in_cstep,
                    outw, outh, outd,
                    input_pad_left, input_pad_top, input_pad_front,
                    n0, ntile, K,
                    pad_value);
            }
            else if (gather_3x3)
            {
                const int threads_per_block = 128;
                const dim3 blocks_per_grid((ntile - 1) / threads_per_block + 1, inch, kernel_d);
                convolution3d_im2col_3x3_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    input, col, inw, inh, ind, input_blob.cstep, outw, outh,
                    stride_w, stride_h, stride_d, input_pad_left, input_pad_top, input_pad_front, pad_value, false, n0, ntile);
            }
            else
            {
                convolution3d_im2col_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
                    input,
                    col,
                    inw, inh, ind, inch, in_cstep,
                    outw, outh, outd,
                    kernel_w, kernel_h, kernel_d,
                    stride_w, stride_h, stride_d,
                    dilation_w, dilation_h, dilation_d,
                    input_pad_left, input_pad_top, input_pad_front,
                    n0, ntile, K,
                    pad_value);
            }
            if (convolution3d_check_launch() != 0)
                return -1;

            const cublasStatus_t status = cublasSgemm(
                                              cublas_handle,
                                              CUBLAS_OP_N, CUBLAS_OP_N,
                                              ntile, num_output, K,
                                              &alpha,
                                              col, ntile,
                                              static_cast<const float*>(weight_blob.gpu_data), K,
                                              &beta,
                                              output + n0, out_cstep);
            if (status != CUBLAS_STATUS_SUCCESS)
            {
                NCNN_LOGE("  *  CUDA Convolution3D forward failed  cublasSgemm returned %d", (int)status);
                return -233;
            }
        }
    }

    if (bias_term || activation_type != 0)
    {
        const int total = num_output * outsize;
        const int threads = 256;
        convolution3d_bias_activation_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(
            output,
            bias_term ? static_cast<const float*>(bias.gpu_data) : 0,
            num_output,
            outsize,
            out_cstep,
            bias_term,
            activation_type,
            param0,
            param1);
        if (convolution3d_check_launch() != 0)
            return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
