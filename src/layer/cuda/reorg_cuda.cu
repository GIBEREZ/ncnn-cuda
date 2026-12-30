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

        template<int MODE, typename Vec2, typename Vec4, typename T>
        __global__ void reorg_stride2_kernel(const T* __restrict__ bottom,
                                             T* __restrict__ top,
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
                const T* src = bottom + (size_t)q * in_cstep + (size_t)(out_y * 2 + sh) * in_w + out_x * 2;
                const int p0 = reorg_output_channel<2, MODE>(q, sh, 0, channels);
                const int p1 = reorg_output_channel<2, MODE>(q, sh, 1, channels);
                T* dst0 = top + (size_t)p0 * out_cstep + (size_t)out_y * outw + out_x;
                T* dst1 = top + (size_t)p1 * out_cstep + (size_t)out_y * outw + out_x;

                if (out_x + 1 < outw
                    && ((size_t)src % alignof(Vec4)) == 0
                    && ((size_t)dst0 % alignof(Vec2)) == 0
                    && ((size_t)dst1 % alignof(Vec2)) == 0)
                {
                    const Vec4 v = *reinterpret_cast<const Vec4*>(src);
                    *reinterpret_cast<Vec2*>(dst0) = Vec2{v.x, v.z};
                    *reinterpret_cast<Vec2*>(dst1) = Vec2{v.y, v.w};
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

        template<int MODE, typename Vec4, typename T>
        __global__ void reorg_stride4_kernel(const T* __restrict__ bottom,
                                             T* __restrict__ top,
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
                const T* src = bottom + (size_t)q * in_cstep + (size_t)(out_y * 4 + sh) * in_w + out_x * 4;
                T v0;
                T v1;
                T v2;
                T v3;

                if (((size_t)src % alignof(Vec4)) == 0)
                {
                    const Vec4 v = *reinterpret_cast<const Vec4*>(src);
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

        // Fix a source channel and a vertical phase per grid row. A lane
        // reads one adjacent triple and writes three coalesced output runs.
        template<typename T>
        __global__ void reorg_stride3_kernel(const T* __restrict__ bottom,
                                             T* __restrict__ top,
                                             int in_w, int outw, int spatial,
                                             size_t in_cstep, size_t channel_step, size_t phase_step)
        {
            const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= (unsigned)spatial)
                return;

            const unsigned y = i / outw;
            const unsigned x = i - y * outw;
            const T* src = bottom + blockIdx.y * in_cstep + (y * 3 + blockIdx.z) * in_w + x * 3;
            T* dst = top + blockIdx.y * channel_step + blockIdx.z * 3 * phase_step + i;
            dst[0] = src[0];
            dst[phase_step] = src[1];
            dst[2 * phase_step] = src[2];
        }

        template<typename T>
        __global__ void reorg_generic_kernel(const T* __restrict__ bottom,
                                             T* __restrict__ top,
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

        template<typename T>
        static int reorg_launch_generic(const CudaMat& input_blob, CudaMat& output_blob, int stride, int mode, cudaStream_t stream)
        {
            const size_t total = (size_t)output_blob.w * output_blob.h * output_blob.c;
            const int threads_per_block = 256;
            const int blocks_per_grid = (int)((total + threads_per_block - 1) / threads_per_block);
            reorg_generic_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data),
                static_cast<T*>(output_blob.gpu_data),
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

    template<typename T, typename Vec2, typename Vec4>
    static int launch_reorg(const CudaMat& input_blob, CudaMat& output_blob, int stride, int mode, cudaStream_t stream)
    {
        const T* bottom = static_cast<const T*>(input_blob.gpu_data);
        T* top = static_cast<T*>(output_blob.gpu_data);

        if (stride == 1)
        {
            const size_t width = (size_t)input_blob.w * input_blob.h * sizeof(T);
            const cudaError_t err = cudaMemcpy2DAsync(top, output_blob.cstep * sizeof(T), bottom, input_blob.cstep * sizeof(T),
                                                      width, input_blob.c, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Reorg forward failed  cudaMemcpy2DAsync failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        const int threads_per_block = 256;
        int ret = 0;
        if (stride == 2)
        {
            const int chunks = (output_blob.w + 1) / 2;
            const size_t total = (size_t)input_blob.c * output_blob.h * chunks;
            const int blocks_per_grid = (int)((total + threads_per_block - 1) / threads_per_block);
            if (mode == 0)
            {
                reorg_stride2_kernel<0, Vec2, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            else
            {
                reorg_stride2_kernel<1, Vec2, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            ret = reorg_check_launch();
        }
        else if (stride == 3 && input_blob.c <= 65535)
        {
            const int spatial = output_blob.w * output_blob.h;
            const size_t channel_step = mode == 0 ? output_blob.cstep * 9 : output_blob.cstep;
            const size_t phase_step = mode == 0 ? output_blob.cstep : output_blob.cstep * input_blob.c;
            const dim3 blocks_per_grid((spatial - 1) / threads_per_block + 1, input_blob.c, 3);
            reorg_stride3_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                bottom, top, input_blob.w, output_blob.w, spatial, input_blob.cstep, channel_step, phase_step);
            ret = reorg_check_launch();
        }
        else if (stride == 4)
        {
            const size_t total = (size_t)input_blob.c * output_blob.h * output_blob.w;
            const int blocks_per_grid = (int)((total + threads_per_block - 1) / threads_per_block);
            if (mode == 0)
            {
                reorg_stride4_kernel<0, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            else
            {
                reorg_stride4_kernel<1, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    bottom, top, input_blob.w, output_blob.w, output_blob.h, input_blob.c,
                    input_blob.cstep, output_blob.cstep, total);
            }
            ret = reorg_check_launch();
        }
        else
        {
            ret = reorg_launch_generic<T>(input_blob, output_blob, stride, mode, stream);
        }

        return ret;
    }

    int reorg_cuda(const CudaMat& input_blob, CudaMat& output_blob, int stride, int mode, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Reorg forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 1u)
            return launch_reorg<unsigned char, uchar2, uchar4>(input_blob, output_blob, stride, mode, stream);
        if (input_blob.elemsize == 2u)
            return launch_reorg<unsigned short, ushort2, ushort4>(input_blob, output_blob, stride, mode, stream);

        return launch_reorg<float, float2, float4>(input_blob, output_blob, stride, mode, stream);
    }

} // namespace ncnn

#endif // NCNN_CUDA
