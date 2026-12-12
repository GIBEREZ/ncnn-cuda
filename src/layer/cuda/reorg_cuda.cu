// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reorg_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

namespace ncnn {

    static int reorg_check_launch()
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    namespace {

        template<int STRIDE, int MODE>
        __device__ __forceinline__ int reorg_output_channel(int q, int sh, int sw, int channels)
        {
            if constexpr (MODE == 0)
                return q * STRIDE * STRIDE + sh * STRIDE + sw;

            return (sh * STRIDE + sw) * channels + q;
        }

        template<int MODE>
        __global__ void reorg_stride2_kernel(const float* __restrict__ bottom,
                                             float* __restrict__ top,
                                             int in_w,
                                             int outw,
                                             int outh,
                                             int channels,
                                             size_t in_cstep,
                                             size_t out_cstep,
                                             size_t total)
        {
            const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= total)
                return;

            const int chunks = (outw + 1) / 2;
            size_t remainder = index;
            const int chunk = (int)(remainder % chunks);
            remainder /= chunks;
            const int out_y = (int)(remainder % outh);
            const int q = (int)(remainder / outh);
            const int out_x = chunk * 2;

#pragma unroll
            for (int sh = 0; sh < 2; sh++)
            {
                const float* src = bottom + (size_t)q * in_cstep + (size_t)(out_y * 2 + sh) * in_w + out_x * 2;
                const int p0 = reorg_output_channel<2, MODE>(q, sh, 0, channels);
                const int p1 = reorg_output_channel<2, MODE>(q, sh, 1, channels);
                float* dst0 = top + (size_t)p0 * out_cstep + (size_t)out_y * outw + out_x;
                float* dst1 = top + (size_t)p1 * out_cstep + (size_t)out_y * outw + out_x;

                if (out_x + 1 < outw
                    && ((size_t)src & 15) == 0
                    && ((size_t)dst0 & 7) == 0
                    && ((size_t)dst1 & 7) == 0)
                {
                    const float4 v = *reinterpret_cast<const float4*>(src);
                    *reinterpret_cast<float2*>(dst0) = make_float2(v.x, v.z);
                    *reinterpret_cast<float2*>(dst1) = make_float2(v.y, v.w);
                }
                else
                {
                    dst0[0] = src[0];
                    dst1[0] = src[1];
                    if (out_x + 1 < outw)
                    {
                        dst0[1] = src[2];
                        dst1[1] = src[3];
                    }
                }
            }
        }

        template<int MODE>
        __global__ void reorg_stride4_kernel(const float* __restrict__ bottom,
                                             float* __restrict__ top,
                                             int in_w,
                                             int outw,
                                             int outh,
                                             int channels,
                                             size_t in_cstep,
                                             size_t out_cstep,
                                             size_t total)
        {
            const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= total)
                return;

            size_t remainder = index;
            const int out_x = (int)(remainder % outw);
            remainder /= outw;
            const int out_y = (int)(remainder % outh);
            const int q = (int)(remainder / outh);

#pragma unroll
            for (int sh = 0; sh < 4; sh++)
            {
                const float* src = bottom + (size_t)q * in_cstep + (size_t)(out_y * 4 + sh) * in_w + out_x * 4;
                float v0;
                float v1;
                float v2;
                float v3;

                if (((size_t)src & 15) == 0)
                {
                    const float4 v = *reinterpret_cast<const float4*>(src);
                    v0 = v.x;
                    v1 = v.y;
                    v2 = v.z;
                    v3 = v.w;
                }
                else
                {
                    v0 = src[0];
                    v1 = src[1];
                    v2 = src[2];
                    v3 = src[3];
                }

                const int p0 = reorg_output_channel<4, MODE>(q, sh, 0, channels);
                const int p1 = reorg_output_channel<4, MODE>(q, sh, 1, channels);
                const int p2 = reorg_output_channel<4, MODE>(q, sh, 2, channels);
                const int p3 = reorg_output_channel<4, MODE>(q, sh, 3, channels);
                const size_t output_offset = (size_t)out_y * outw + out_x;

                top[(size_t)p0 * out_cstep + output_offset] = v0;
                top[(size_t)p1 * out_cstep + output_offset] = v1;
                top[(size_t)p2 * out_cstep + output_offset] = v2;
                top[(size_t)p3 * out_cstep + output_offset] = v3;
            }
        }

        __global__ void reorg_generic_kernel(const float* __restrict__ bottom,
                                             float* __restrict__ top,
                                             int in_w,
                                             int outw,
                                             int outh,
                                             int channels,
                                             int stride,
                                             int mode,
                                             size_t in_cstep,
                                             size_t out_cstep,
                                             size_t total)
        {
            const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (index >= total)
                return;

            size_t remainder = index;
            const int out_x = (int)(remainder % outw);
            remainder /= outw;
            const int out_y = (int)(remainder % outh);
            remainder /= outh;
            const int output_channel = (int)(remainder % (channels * stride * stride));

            int q;
            int zi;
            if (mode == 0)
            {
                q = output_channel / (stride * stride);
                zi = output_channel % (stride * stride);
            }
            else
            {
                q = output_channel % channels;
                zi = output_channel / channels;
            }

            const int in_y = out_y * stride + zi / stride;
            const int in_x = out_x * stride + zi % stride;
            top[(size_t)output_channel * out_cstep + (size_t)out_y * outw + out_x] =
                bottom[(size_t)q * in_cstep + (size_t)in_y * in_w + in_x];
        }

        static int reorg_launch_generic(const CudaMat& input_blob, CudaMat& output_blob, int stride, int mode)
        {
            const size_t total = (size_t)output_blob.w * output_blob.h * output_blob.c;
            const int threads = 256;
            const int blocks = (int)((total + threads - 1) / threads);
            reorg_generic_kernel<<<blocks, threads>>>(
                static_cast<const float*>(input_blob.gpu_data),
                static_cast<float*>(output_blob.gpu_data),
                input_blob.w,
                output_blob.w,
                output_blob.h,
                input_blob.c,
                stride,
                mode,
                input_blob.cstep,
                output_blob.cstep,
                total);
            return reorg_check_launch();
        }

    } // namespace

    int reorg_cuda(const CudaMat& input_blob, CudaMat& output_blob, int stride, int mode)
    {
        const float* bottom = static_cast<const float*>(input_blob.gpu_data);
        float* top = static_cast<float*>(output_blob.gpu_data);

        if (stride == 1)
        {
            const size_t bytes = (size_t)output_blob.c * output_blob.cstep * sizeof(float);
            const cudaError_t err = cudaMemcpyAsync(top, bottom, bytes, cudaMemcpyDeviceToDevice, 0);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Reorg forward failed  CUDA device copy failed: %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        const int threads = 256;
        int ret = 0;
        if (stride == 2)
        {
            const int chunks = (output_blob.w + 1) / 2;
            const size_t total = (size_t)input_blob.c * output_blob.h * chunks;
            const int blocks = (int)((total + threads - 1) / threads);
            if (mode == 0)
            {
                reorg_stride2_kernel<0><<<blocks, threads>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            else
            {
                reorg_stride2_kernel<1><<<blocks, threads>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            ret = reorg_check_launch();
        }
        else if (stride == 4)
        {
            const size_t total = (size_t)input_blob.c * output_blob.h * output_blob.w;
            const int blocks = (int)((total + threads - 1) / threads);
            if (mode == 0)
            {
                reorg_stride4_kernel<0><<<blocks, threads>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            else
            {
                reorg_stride4_kernel<1><<<blocks, threads>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            ret = reorg_check_launch();
        }
        else
        {
            ret = reorg_launch_generic(input_blob, output_blob, stride, mode);
        }


        return ret;
    }

} // namespace ncnn

#endif // NCNN_CUDA
