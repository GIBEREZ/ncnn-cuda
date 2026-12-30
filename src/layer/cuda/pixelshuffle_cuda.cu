// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pixelshuffle_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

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

// Each thread interleaves adjacent horizontal phases for a group of source
// pixels. The two layouts differ only in the phase and channel strides.
template<int FACTOR, int GROUP, typename Input, typename Output>
__global__ void pixelshuffle_interleave_kernel(const Input* __restrict__ bottom,
                                               Output* __restrict__ top,
                                               int groups,
                                               int outh,
                                               size_t phase_step,
                                               size_t channel_step,
                                               size_t out_cstep)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= groups || y >= outh)
        return;

    const int row = y / FACTOR;
    const int phase = (y - row * FACTOR) * FACTOR;
    const Input* src = bottom + blockIdx.z * channel_step + phase * phase_step + (size_t)row * groups + x;
    Output* dst = top + blockIdx.z * out_cstep + ((size_t)y * groups + x) * (FACTOR == 3 ? 3 : 1);

    const Input a = src[0];
    const Input b = src[phase_step];
    if constexpr (FACTOR == 2)
    {
        if constexpr (GROUP == 2)
            *dst = Output{a.x, b.x, a.y, b.y};
        else
            *dst = Output{a, b};
    }
    else if constexpr (FACTOR == 3)
    {
        const Input c = src[2 * phase_step];
        if constexpr (GROUP == 4)
        {
            dst[0] = Output{a.x, b.x, c.x, a.y};
            dst[1] = Output{b.y, c.y, a.z, b.z};
            dst[2] = Output{c.z, a.w, b.w, c.w};
        }
        else
        {
            dst[0] = a;
            dst[1] = b;
            dst[2] = c;
        }
    }
    else
    {
        *dst = Output{a, b, src[2 * phase_step], src[3 * phase_step]};
    }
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

// A preallocated tensor can be a view with an offset or a custom cstep.
template<typename Vector>
static bool pixelshuffle_aligned(const CudaMat& blob)
{
    return (reinterpret_cast<uintptr_t>(blob.gpu_data) | (blob.cstep * blob.elemsize)) % alignof(Vector) == 0;
}

template<int FACTOR, int GROUP, typename Input, typename Output>
static int launch_interleave(const CudaMat& input_blob, CudaMat& output_blob, int mode, cudaStream_t stream)
{
    const int groups = input_blob.w / GROUP;
    const size_t in_cstep = input_blob.cstep / GROUP;
    const size_t phase_step = mode == 0 ? in_cstep : in_cstep * output_blob.c;
    const size_t channel_step = mode == 0 ? in_cstep * FACTOR * FACTOR : in_cstep;
    const size_t out_cstep = output_blob.cstep * output_blob.elemsize / sizeof(Output);
    const dim3 threads_per_block = groups <= 16 ? dim3(16, 8) : dim3(32, 4);
    const dim3 blocks_per_grid((groups + threads_per_block.x - 1) / threads_per_block.x,
                               (output_blob.h + threads_per_block.y - 1) / threads_per_block.y, output_blob.c);
    pixelshuffle_interleave_kernel<FACTOR, GROUP><<<blocks_per_grid, threads_per_block, 0, stream>>>(
        static_cast<const Input*>(input_blob.gpu_data), static_cast<Output*>(output_blob.gpu_data),
        groups, output_blob.h, phase_step, channel_step, out_cstep);
    return pixelshuffle_check_launch();
}

template<typename T, typename Vec2, typename Vec4>
int launch_pixelshuffle(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor, int mode, cudaStream_t stream)
{
    const T* bottom = static_cast<const T*>(input_blob.gpu_data);
    T* top = static_cast<T*>(output_blob.gpu_data);

    if (upscale_factor == 1)
    {
        const size_t width = (size_t)input_blob.w * input_blob.h * sizeof(T);
        const cudaError_t err = cudaMemcpy2DAsync(top, output_blob.cstep * sizeof(T), bottom, input_blob.cstep * sizeof(T),
                                                  width, input_blob.c, cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  CUDA device copy failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    if (output_blob.h <= 65535 * 4 && output_blob.c <= 65535)
    {
        if (upscale_factor == 2)
        {
            if (input_blob.w % 2 == 0 && pixelshuffle_aligned<Vec2>(input_blob) && pixelshuffle_aligned<Vec4>(output_blob))
                return launch_interleave<2, 2, Vec2, Vec4>(input_blob, output_blob, mode, stream);
            if (pixelshuffle_aligned<Vec2>(output_blob))
                return launch_interleave<2, 1, T, Vec2>(input_blob, output_blob, mode, stream);
        }
        if (upscale_factor == 3)
        {
            if (input_blob.w % 4 == 0 && pixelshuffle_aligned<Vec4>(input_blob) && pixelshuffle_aligned<Vec4>(output_blob))
                return launch_interleave<3, 4, Vec4, Vec4>(input_blob, output_blob, mode, stream);
            return launch_interleave<3, 1, T, T>(input_blob, output_blob, mode, stream);
        }
        if (upscale_factor == 4 && pixelshuffle_aligned<Vec4>(output_blob))
            return launch_interleave<4, 1, T, Vec4>(input_blob, output_blob, mode, stream);
    }

    const dim3 threads_per_block(32, 8);
    const unsigned int blocks_y = (output_blob.h + threads_per_block.y - 1) / threads_per_block.y;
    const dim3 blocks_per_grid((output_blob.w + threads_per_block.x - 1) / threads_per_block.x,
                               blocks_y < 65535 ? blocks_y : 65535, output_blob.c < 65535 ? output_blob.c : 65535);
    pixelshuffle_scalar_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        bottom, top, input_blob.w, upscale_factor,
        output_blob.w, output_blob.h, output_blob.c,
        input_blob.cstep, output_blob.cstep, mode);
    return pixelshuffle_check_launch();
}

} // namespace

int pixelshuffle_cuda(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor, int mode, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA PixelShuffle forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (input_blob.elemsize == 1u)
        return launch_pixelshuffle<unsigned char, uchar2, uchar4>(input_blob, output_blob, upscale_factor, mode, stream);
    if (input_blob.elemsize == 2u)
        return launch_pixelshuffle<unsigned short, ushort2, ushort4>(input_blob, output_blob, upscale_factor, mode, stream);

    return launch_pixelshuffle<float, float2, float4>(input_blob, output_blob, upscale_factor, mode, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
