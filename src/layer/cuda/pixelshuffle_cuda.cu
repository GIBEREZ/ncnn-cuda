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

template<int UPSCALE_FACTOR, int MODE>
__global__ void pixelshuffle_vec2_kernel(const float* __restrict__ bottom,
                                         float* __restrict__ top,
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

    const float v0 = bottom[(size_t)q0 * in_cstep + input_offset];
    const float v1 = bottom[(size_t)q1 * in_cstep + input_offset];
    *reinterpret_cast<float2*>(top + output_offset) = make_float2(v0, v1);
}

template<int MODE>
__global__ void pixelshuffle_vec4_kernel(const float* __restrict__ bottom,
                                         float* __restrict__ top,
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

    const float v0 = bottom[(size_t)q0 * in_cstep + input_offset];
    const float v1 = bottom[(size_t)q1 * in_cstep + input_offset];
    const float v2 = bottom[(size_t)q2 * in_cstep + input_offset];
    const float v3 = bottom[(size_t)q3 * in_cstep + input_offset];
    *reinterpret_cast<float4*>(top + output_offset) = make_float4(v0, v1, v2, v3);
}

__global__ void pixelshuffle_scalar_kernel(const float* __restrict__ bottom,
                                           float* __restrict__ top,
                                           int w,
                                           int h,
                                           int upscale_factor,
                                           int outw,
                                           int outh,
                                           int outc,
                                           size_t in_cstep,
                                           size_t out_cstep,
                                           int mode)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int output_channel = blockIdx.z;
    if (x >= outw || y >= outh)
        return;

    const int input_x = x / upscale_factor;
    const int input_y = y / upscale_factor;
    const int sw = x - input_x * upscale_factor;
    const int sh = y - input_y * upscale_factor;

    int q;
    if (mode == 0)
        q = output_channel * upscale_factor * upscale_factor + sh * upscale_factor + sw;
    else
        q = (sh * upscale_factor + sw) * outc + output_channel;

    const size_t input_offset = (size_t)q * in_cstep + (size_t)input_y * w + input_x;
    const size_t output_offset = (size_t)output_channel * out_cstep + (size_t)y * outw + x;
    top[output_offset] = bottom[input_offset];
}

template<int MODE>
static int launch_vec_kernel(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor)
{
    const dim3 block(128);
    const dim3 grid((input_blob.w + block.x - 1) / block.x, output_blob.h, output_blob.c);
    const float* bottom = static_cast<const float*>(input_blob.gpu_data);
    float* top = static_cast<float*>(output_blob.gpu_data);

    if (upscale_factor == 2)
    {
        pixelshuffle_vec2_kernel<2, MODE><<<grid, block>>>(
            bottom, top, input_blob.w, output_blob.h, output_blob.c,
            input_blob.cstep, output_blob.cstep);
    }
    else
    {
        pixelshuffle_vec4_kernel<MODE><<<grid, block>>>(
            bottom, top, input_blob.w, output_blob.h, output_blob.c,
            input_blob.cstep, output_blob.cstep);
    }

    return pixelshuffle_check_launch();
}

int launch_pixelshuffle(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor, int mode)
{
    const float* bottom = static_cast<const float*>(input_blob.gpu_data);
    float* top = static_cast<float*>(output_blob.gpu_data);

    if (upscale_factor == 1)
    {
        const size_t bytes = input_blob.c * input_blob.cstep * sizeof(float);
        const cudaError_t err = cudaMemcpyAsync(top, bottom, bytes, cudaMemcpyDeviceToDevice, 0);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA PixelShuffle forward failed  CUDA device copy failed: %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int ret;
    if (upscale_factor == 2)
        ret = mode == 0 ? launch_vec_kernel<0>(input_blob, output_blob, 2) : launch_vec_kernel<1>(input_blob, output_blob, 2);
    else if (upscale_factor == 4)
        ret = mode == 0 ? launch_vec_kernel<0>(input_blob, output_blob, 4) : launch_vec_kernel<1>(input_blob, output_blob, 4);
    else
    {
        const dim3 block(32, 8);
        const dim3 grid((output_blob.w + block.x - 1) / block.x,
                        (output_blob.h + block.y - 1) / block.y,
                        output_blob.c);
        pixelshuffle_scalar_kernel<<<grid, block>>>(
            bottom, top, input_blob.w, input_blob.h, upscale_factor,
            output_blob.w, output_blob.h, output_blob.c,
            input_blob.cstep, output_blob.cstep, mode);
        ret = pixelshuffle_check_launch();
    }

    return ret;
}

} // namespace

int pixelshuffle_cuda(const CudaMat& input_blob, CudaMat& output_blob, int upscale_factor, int mode)
{
    return launch_pixelshuffle(input_blob, output_blob, upscale_factor, mode);
}

} // namespace ncnn

#endif // NCNN_CUDA
