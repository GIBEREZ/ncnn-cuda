// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pixelshuffle_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

static int pixelshuffle_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA PixelShuffle forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

namespace {

template<int UPSCALE_FACTOR, int MODE>
__device__ __forceinline__ int source_channel(int output_channel, int sh, int sw, int output_channels)
{
    if constexpr (MODE == 0)
        return output_channel * UPSCALE_FACTOR * UPSCALE_FACTOR + sh * UPSCALE_FACTOR + sw;

    return (sh * UPSCALE_FACTOR + sw) * output_channels + output_channel;
}

template<int UPSCALE_FACTOR, int MODE, typename Vec2, typename T>
__global__ void pixelshuffle_vec2_kernel(const T* __restrict__ bottom,
                                         T* __restrict__ top,
                                         int w,
                                         int outh,
                                         int outc,
                                         size_t in_cstep,
                                         size_t out_cstep)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int output_y = blockIdx.y;
    const int output_channel = blockIdx.z;
    if (x >= w)
        return;

    const int input_y = output_y / UPSCALE_FACTOR;
    const int sh = output_y - input_y * UPSCALE_FACTOR;
    const int q0 = source_channel<UPSCALE_FACTOR, MODE>(output_channel, sh, 0, outc);
    const int q1 = source_channel<UPSCALE_FACTOR, MODE>(output_channel, sh, 1, outc);

    const size_t input_offset = (size_t)input_y * w + x;
    const int outw = w * UPSCALE_FACTOR;
    const size_t output_offset = (size_t)output_channel * out_cstep + (size_t)output_y * outw + (size_t)x * UPSCALE_FACTOR;

    const T v0 = bottom[(size_t)q0 * in_cstep + input_offset];
    const T v1 = bottom[(size_t)q1 * in_cstep + input_offset];
    *reinterpret_cast<Vec2*>(top + output_offset) = Vec2{v0, v1};
}

template<int MODE, typename Vec4, typename T>
__global__ void pixelshuffle_vec4_kernel(const T* __restrict__ bottom,
                                         T* __restrict__ top,
                                         int w,
                                         int outh,
                                         int outc,
                                         size_t in_cstep,
                                         size_t out_cstep)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int output_y = blockIdx.y;
    const int output_channel = blockIdx.z;
    if (x >= w)
        return;

    const int input_y = output_y / 4;
    const int sh = output_y - input_y * 4;
    const int q0 = source_channel<4, MODE>(output_channel, sh, 0, outc);
    const int q1 = source_channel<4, MODE>(output_channel, sh, 1, outc);
    const int q2 = source_channel<4, MODE>(output_channel, sh, 2, outc);
    const int q3 = source_channel<4, MODE>(output_channel, sh, 3, outc);

    const size_t input_offset = (size_t)input_y * w + x;
    const int outw = w * 4;
    const size_t output_offset = (size_t)output_channel * out_cstep + (size_t)output_y * outw + (size_t)x * 4;

    const T v0 = bottom[(size_t)q0 * in_cstep + input_offset];
    const T v1 = bottom[(size_t)q1 * in_cstep + input_offset];
    const T v2 = bottom[(size_t)q2 * in_cstep + input_offset];
    const T v3 = bottom[(size_t)q3 * in_cstep + input_offset];
    *reinterpret_cast<Vec4*>(top + output_offset) = Vec4{v0, v1, v2, v3};
}

template<typename T>
__global__ void pixelshuffle_scalar_kernel(const T* __restrict__ bottom,
                                           T* __restrict__ top,
                                           int w,
                                           int upscale_factor,
                                           int outw,
                                           int outh,
                                           int outc,
                                           size_t in_cstep,
                                           size_t out_cstep,
                                           int mode)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= outw)
        return;

    const int input_x = x / upscale_factor;
    const int sw = x - input_x * upscale_factor;
    for (unsigned int y = blockIdx.y * blockDim.y + threadIdx.y; y < (unsigned int)outh; y += gridDim.y * blockDim.y)
    {
        const int input_y = (int)y / upscale_factor;
        const int sh = (int)y - input_y * upscale_factor;
        const int subpixel = sh * upscale_factor + sw;
        for (int output_channel = blockIdx.z; output_channel < outc; output_channel += gridDim.z)
        {
            const int q = mode == 0 ? output_channel * upscale_factor * upscale_factor + subpixel
                                     : subpixel * outc + output_channel;
            const size_t input_offset = (size_t)q * in_cstep + (size_t)input_y * w + input_x;
            const size_t output_offset = (size_t)output_channel * out_cstep + (size_t)y * outw + x;
            top[output_offset] = bottom[input_offset];
        }
    }
}

template<int MODE, typename T, typename Vec2, typename Vec4>
static int launch_vec_kernel(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor)
{
    const dim3 threads_per_block(128);
    const dim3 blocks_per_grid((input_blob.w + threads_per_block.x - 1) / threads_per_block.x, output_blob.h, output_blob.c);
    const T* bottom = static_cast<const T*>(input_blob.gpu_data);
    T* top = static_cast<T*>(output_blob.gpu_data);

    if (upscale_factor == 2)
    {
        pixelshuffle_vec2_kernel<2, MODE, Vec2><<<blocks_per_grid, threads_per_block>>>(
            bottom, top, input_blob.w, output_blob.h, output_blob.c,
            input_blob.cstep, output_blob.cstep);
    }
    else
    {
        pixelshuffle_vec4_kernel<MODE, Vec4><<<blocks_per_grid, threads_per_block>>>(
            bottom, top, input_blob.w, output_blob.h, output_blob.c,
            input_blob.cstep, output_blob.cstep);
    }

    return pixelshuffle_check_launch();
}

template<typename T, typename Vec2, typename Vec4>
int launch_pixelshuffle(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor, int mode)
{
    const T* bottom = static_cast<const T*>(input_blob.gpu_data);
    T* top = static_cast<T*>(output_blob.gpu_data);

    if (upscale_factor == 1)
    {
        const size_t width = (size_t)input_blob.w * input_blob.h * sizeof(T);
        const cudaError_t err = cudaMemcpy2DAsync(top, output_blob.cstep * sizeof(T), bottom, input_blob.cstep * sizeof(T),
                                                  width, input_blob.c, cudaMemcpyDeviceToDevice, 0);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  CUDA device copy failed: %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int ret;
    if ((upscale_factor == 2 || upscale_factor == 4)
        && output_blob.h <= 65535 && output_blob.c <= 65535)
        ret = mode == 0 ? launch_vec_kernel<0, T, Vec2, Vec4>(input_blob, output_blob, upscale_factor)
                        : launch_vec_kernel<1, T, Vec2, Vec4>(input_blob, output_blob, upscale_factor);
    else
    {
        const dim3 threads_per_block(32, 8);
        const unsigned int blocks_y = (output_blob.h + threads_per_block.y - 1) / threads_per_block.y;
        const dim3 blocks_per_grid((output_blob.w + threads_per_block.x - 1) / threads_per_block.x,
                                   blocks_y < 65535 ? blocks_y : 65535, output_blob.c < 65535 ? output_blob.c : 65535);
        pixelshuffle_scalar_kernel<<<blocks_per_grid, threads_per_block>>>(
            bottom, top, input_blob.w, upscale_factor,
            output_blob.w, output_blob.h, output_blob.c,
            input_blob.cstep, output_blob.cstep, mode);
        ret = pixelshuffle_check_launch();
    }

    return ret;
}

} // namespace

int pixelshuffle_cuda(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor, int mode)
{
    if (input_blob.elemsize == 2u)
        return launch_pixelshuffle<unsigned short, ushort2, ushort4>(input_blob, output_blob, upscale_factor, mode);

    return launch_pixelshuffle<float, float2, float4>(input_blob, output_blob, upscale_factor, mode);
}

} // namespace ncnn

#endif // NCNN_CUDA
