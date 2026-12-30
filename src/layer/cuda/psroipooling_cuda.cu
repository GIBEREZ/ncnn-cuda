// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "psroipooling_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

    struct PSROIPoolingBFloat
    {
        unsigned short bits;

        __device__ operator float() const
        {
            return __uint_as_float((unsigned int)bits << 16);
        }

        __device__ void operator=(float x)
        {
            bits = (unsigned short)((__float_as_uint(x) + 0x8000u) >> 16);
        }
    };

    static __device__ float coordinate(unsigned short value, bool bf16)
    {
        return bf16 ? __uint_as_float((unsigned int)value << 16) : __half2float(__ushort_as_half(value));
    }

    static __device__ float4 load_roi(const void* roi, bool narrow, bool bf16)
    {
        if (!narrow)
            return *static_cast<const float4*>(roi);
        const ushort4 bits = *static_cast<const ushort4*>(roi);
        return make_float4(coordinate(bits.x, bf16), coordinate(bits.y, bf16), coordinate(bits.z, bf16), coordinate(bits.w, bf16));
    }

    static __device__ int2 bin_bounds(float first, float last, int index, int bins, int length, float scale)
    {
        // Position-sensitive pooling rounds image coordinates before scaling.
        const float origin = roundf(first) * scale;
        const float end = __fmul_rn(roundf(last + 1.f), scale);
        const float step = fmaxf(end - origin, 0.1f) / bins;
        const int lo = __float2int_rd(origin + __fmul_rn(index, step));
        const int hi = __float2int_ru(origin + __fmul_rn(index + 1, step));
        return make_int2(min(max(lo, 0), length), min(max(hi, 0), length));
    }

    template<typename T, int lanes>
    static __global__ void psroipooling_kernel(const T* input, const void* roi, T* output, int w, int h, int outw, int outh,
                                               size_t in_step, size_t out_step, int count, float scale, bool narrow, bool bf16)
    {
        const int i = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
        if (i >= count)
            return;

        const int q = i / (outw * outh);
        const int bin = i - q * outw * outh;
        const float4 box = load_roi(roi, narrow, bf16);
        const unsigned mask = lanes == 8 ? 0xffu << (threadIdx.x & 24) : 0xffffffffu;
        const int group = lanes == 8 ? 8 : 32;
        int2 bx, by;
        if (lanes == 1)
        {
            bx = bin_bounds(box.x, box.z, bin % outw, outw, w, scale);
            by = bin_bounds(box.y, box.w, bin / outw, outh, h, scale);
        }
        else
        {
            // Adjacent lanes compute the horizontal and vertical bounds
            // together. Broadcast each pair within its own reduction group.
            const bool x = (threadIdx.x & 1) == 0;
            const int2 bounds = bin_bounds(x ? box.x : box.y, x ? box.z : box.w, x ? bin % outw : bin / outw,
                                           x ? outw : outh, x ? w : h, scale);
            bx = make_int2(__shfl_sync(mask, bounds.x, 0, group), __shfl_sync(mask, bounds.y, 0, group));
            by = make_int2(__shfl_sync(mask, bounds.x, 1, group), __shfl_sync(mask, bounds.y, 1, group));
        }
        const T* plane = input + i * in_step;
        const int width = bx.y - bx.x;
        const int height = by.y - by.x;
        const int lane = threadIdx.x % lanes;
        if (width <= 0 || height <= 0)
        {
            if (lane == 0)
                output[q * out_step + bin] = 0.f;
            return;
        }

        // Cooperating lanes traverse contiguous row segments. Short rows
        // share a warp, while large bins can use a full block.
        float value = 0.f;
        if (lanes == 8 && width <= 8)
        {
            // A single segment fits in the group. Issue independent row
            // loads without a nested loop or per-lane division.
            if (lane < width)
            {
                const T* column = plane + bx.x + lane;
#pragma unroll 4
                for (int y = by.x; y < by.y; ++y)
                    value += (float)column[y * w];
            }
        }
        else
        {
            const int shift = lanes == 1 ? 0 : min(lanes == 8 ? 3 : 5, 32 - __clz(width - 1));
            const int row_lanes = 1 << shift;
            for (int y = by.x + (lane >> shift); y < by.y; y += lanes >> shift)
                for (int x = bx.x + (lane & (row_lanes - 1)); x < bx.y; x += row_lanes)
                    value += (float)plane[y * w + x];
        }

        if (lanes > 1)
        {
            for (int delta = group / 2; delta; delta >>= 1)
                value += __shfl_down_sync(mask, value, delta, group);
        }
        if (lanes == 128)
        {
            __shared__ float partial[4];
            if ((lane & 31) == 0)
                partial[lane >> 5] = value;
            __syncthreads();
            if (lane == 0)
                value = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        }
        if (lane == 0)
            output[q * out_step + bin] = value / (width * height);
    }

    template<typename T, int lanes>
    static void launch_bins(const CudaMat& input, const CudaMat& roi, CudaMat& output, float scale, bool bf16, cudaStream_t stream)
    {
        const int count = output.w * output.h * output.c;
        const int threads_per_block = 128;
        const int blocks_per_grid = 1 + (count - 1) / (threads_per_block / lanes);
        psroipooling_kernel<T, lanes><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            static_cast<const T*>(input.gpu_data), roi.gpu_data, static_cast<T*>(output.gpu_data),
            input.w, input.h, output.w, output.h, input.cstep, output.cstep, count, scale, roi.elemsize == 2u, bf16);
    }

    template<typename T>
    static void launch(const CudaMat& input, const CudaMat& roi, CudaMat& output, float scale, bool bf16, cudaStream_t stream)
    {
        const int pixels_per_bin = input.w * input.h / (output.w * output.h);
        if (pixels_per_bin >= 1024)
            launch_bins<T, 128>(input, roi, output, scale, bf16, stream);
        else if (pixels_per_bin >= 128)
            launch_bins<T, 32>(input, roi, output, scale, bf16, stream);
        else if (pixels_per_bin >= 16)
            launch_bins<T, 8>(input, roi, output, scale, bf16, stream);
        else
            launch_bins<T, 1>(input, roi, output, scale, bf16, stream);
    }

    int psroipooling_cuda(const CudaMat& input_blob, const CudaMat& roi, CudaMat& output_blob, float spatial_scale, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA PSROIPooling forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == 4u)
            launch<float>(input_blob, roi, output_blob, spatial_scale, opt.use_bf16_storage, stream);
        else if (opt.use_bf16_storage)
            launch<PSROIPoolingBFloat>(input_blob, roi, output_blob, spatial_scale, true, stream);
        else
            launch<__half>(input_blob, roi, output_blob, spatial_scale, false, stream);

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA PSROIPooling forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
