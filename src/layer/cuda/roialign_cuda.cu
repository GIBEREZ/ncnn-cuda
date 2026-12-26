// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "roialign_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

    struct ROIAlignBFloat
    {
        unsigned short bits;

        __device__ operator float() const { return __uint_as_float((unsigned int)bits << 16); }
        __device__ void operator=(float value) { bits = (__float_as_uint(value) + 0x8000u) >> 16; }
    };

    static __device__ __forceinline__ float roialign_coord(unsigned short bits, bool bf16)
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    struct ROIAlignBin
    {
        float start;
        float size;
        int samples;
    };

    static __device__ __forceinline__ ROIAlignBin roialign_bin(float first, float last, int length, int pooled,
                                                               int index, float scale, int ratio, bool aligned, int version)
    {
        // The adaptive sample count is discontinuous at integer bin extents.
        // Round the products separately, as in the CPU coordinate calculation.
        const float shift = aligned ? 0.5f : 0.f;
        const float origin = __fmul_rn(first, scale) - shift;
        const float extent = (__fmul_rn(last, scale) - shift) - origin;
        const float size = (aligned ? extent : fmaxf(extent, 1.f)) / pooled;
        float start = origin + __fmul_rn((float)index, size);
        float span = size;
        if (version == 0)
        {
            // Only the grid count and start are clipped. Sample spacing uses the original bin.
            const float end = origin + __fmul_rn((float)(index + 1), size);
            start = fminf(fmaxf(start, 0.f), (float)length);
            span = fminf(fmaxf(end, 0.f), (float)length) - start;
            if (span <= 0.f)
                return {start, size, 0};
        }
        return {start, size, ratio > 0 ? ratio : __float2int_ru(span)};
    }

    template<typename T>
    static __device__ __forceinline__ float roialign_sample(const T* src, int w, int h, float x, float y)
    {
        x = fminf(fmaxf(x, 0.f), (float)(w - 1));
        y = fminf(fmaxf(y, 0.f), (float)(h - 1));
        const int x0 = (int)x;
        const int y0 = (int)y;
        const int x1 = min(x0 + 1, w - 1);
        const int y1 = min(y0 + 1, h - 1);
        const float dx = x - x0;
        const float dy = y - y0;
        const float top = (float)src[y0 * w + x0] * (1.f - dx) + (float)src[y0 * w + x1] * dx;
        const float bottom = (float)src[y1 * w + x0] * (1.f - dx) + (float)src[y1 * w + x1] * dx;
        return top * (1.f - dy) + bottom * dy;
    }

    template<typename T>
    static __global__ void roialign_kernel(const T* input, const void* roi, T* output, int w, int h, int outw, int outh,
                                          size_t in_step, size_t out_step, int count, float scale, int ratio,
                                          bool aligned, int version, bool roi16, bool bf16)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= count)
            return;

        const int plane = outw * outh;
        const int q = index / plane;
        const int bin = index - q * plane;
        const int row = bin / outw;
        const int col = bin - row * outw;

        // A single device-resident ROI is shared by every channel.
        float4 rect;
        if (roi16)
        {
            const unsigned short* r = static_cast<const unsigned short*>(roi);
            rect = make_float4(roialign_coord(r[0], bf16), roialign_coord(r[1], bf16),
                               roialign_coord(r[2], bf16), roialign_coord(r[3], bf16));
        }
        else
        {
            const float* r = static_cast<const float*>(roi);
            rect = make_float4(r[0], r[1], r[2], r[3]);
        }

        const ROIAlignBin bx = roialign_bin(rect.x, rect.z, w, outw, col, scale, ratio, aligned, version);
        const ROIAlignBin by = roialign_bin(rect.y, rect.w, h, outh, row, scale, ratio, aligned, version);
        const size_t dst = q * out_step + bin;
        if (bx.samples <= 0 || by.samples <= 0)
        {
            output[dst] = 0.f;
            return;
        }

        const T* src = input + q * in_step;
        float sum = 0.f;
        for (int iy = 0; iy < by.samples; ++iy)
        {
            const float y = by.start + (iy + 0.5f) * by.size / by.samples;
            if (version == 1 && (y < -1.f || y > h))
                continue;

            for (int ix = 0; ix < bx.samples; ++ix)
            {
                const float x = bx.start + (ix + 0.5f) * bx.size / bx.samples;
                if (version == 1 && (x < -1.f || x > w))
                    continue;
                sum += roialign_sample(src, w, h, x, y);
            }
        }
        // Version 1 includes the outside samples (zero) in the denominator.
        output[dst] = sum / ((float)bx.samples * by.samples);
    }

    template<typename T>
    static void launch_roialign(const CudaMat& input_blob, const CudaMat& roi, CudaMat& output_blob,
                                float scale, int ratio, bool aligned, int version, bool bf16, cudaStream_t stream)
    {
        const int count = output_blob.w * output_blob.h * output_blob.c;
        const int threads_per_block = 128;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        roialign_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(input_blob.gpu_data), roi.gpu_data, static_cast<T*>(output_blob.gpu_data),
            input_blob.w, input_blob.h, output_blob.w, output_blob.h, input_blob.cstep, output_blob.cstep,
            count, scale, ratio, aligned, version, roi.elemsize == 2u, bf16);
    }

    int roialign_cuda(const CudaMat& input_blob, const CudaMat& roi, CudaMat& output_blob,
                      float spatial_scale, int sampling_ratio, bool aligned, int version, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ROIAlign forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
            launch_roialign<float>(input_blob, roi, output_blob, spatial_scale, sampling_ratio, aligned, version, opt.use_bf16_storage, stream);
        else if (opt.use_bf16_storage)
            launch_roialign<ROIAlignBFloat>(input_blob, roi, output_blob, spatial_scale, sampling_ratio, aligned, version, opt.use_bf16_storage, stream);
        else
            launch_roialign<__half>(input_blob, roi, output_blob, spatial_scale, sampling_ratio, aligned, version, opt.use_bf16_storage, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ROIAlign forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
