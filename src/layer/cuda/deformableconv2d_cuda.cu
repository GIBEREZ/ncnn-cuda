// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deformableconv2d_cuda.h"

#if NCNN_CUDA

#include "command.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

    namespace {

    static __device__ __forceinline__ float read_value(float value, bool)
    {
        return value;
    }

    static __device__ __forceinline__ float read_value(unsigned short bits, bool bf16)
    {
        return bf16 ? __uint_as_float((unsigned)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    static __device__ __forceinline__ void write_value(float& dst, float value, bool)
    {
        dst = value;
    }

    static __device__ __forceinline__ void write_value(unsigned short& dst, float value, bool bf16)
    {
        // Match NCNN's BF16 halfway rule.
        dst = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
    }

    struct Activation
    {
        int type;
        float a, b;

        __device__ __forceinline__ float operator()(float x) const
        {
            switch (type)
            {
            case 1: return fmaxf(0.f, x);
            case 2: return x > 0.f ? x : x * a;
            case 3: return fminf(b, fmaxf(a, x));
            case 4: return 1.f / (1.f + expf(-fminf(88.3762627f, fmaxf(-88.3762627f, x))));
            case 5: return x * tanhf(logf(1.f + expf(x)));
            case 6:
            {
                const float lower = -b / a;
                return x < lower ? 0.f : x > 1.f / a + lower ? x : x * (a * x + b);
            }
            default: return x;
            }
        }
    };

    struct Parameters
    {
        int w, h, channels, input_step;
        int outw, spatial, output_step, count;
        int kw, kh, sw, sh, dw, dh, left, top;
        int offset_step, mask_step;
        bool bf16;
        Activation activation;
    };

    // Reuse offsets, interpolation and the mask across a tile of output channels.
    template<typename T, typename W, int tile>
    static __global__ void deformableconv2d_kernel(const T* input, const T* offset, const T* mask,
                                                  const W* weights, const float* bias, T* output, Parameters p)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count / tile)
            return;
        const int oc = index / p.spatial * tile;
        const int pos = index % p.spatial;
        const int x = pos % p.outw * p.sw - p.left;
        const int y = pos / p.outw * p.sh - p.top;
        const int taps = p.kw * p.kh;
        float sum[tile];
#pragma unroll
        for (int t = 0; t < tile; ++t)
            sum[t] = bias ? bias[oc + t] : 0.f;
        for (int k = 0; k < taps; ++k)
        {
            const int off = 2 * k * p.offset_step + pos;
            const float fy = y + k / p.kw * p.dh + read_value(offset[off], p.bf16);
            const float fx = x + k % p.kw * p.dw + read_value(offset[off + p.offset_step], p.bf16);
            if (fx <= -1.f || fy <= -1.f || fx >= p.w || fy >= p.h)
                continue;

            const int ix = __float2int_rd(fx);
            const int iy = __float2int_rd(fy);
            const float dx = fx - ix;
            const float dy = fy - iy;
            // Clamp the addresses once. Outside neighbors get zero coefficient,
            // so no channel iteration needs another boundary test.
            const int x0 = max(0, ix);
            const int x1 = min(p.w - 1, ix + 1);
            const int row0 = max(0, iy) * p.w;
            const int row1 = min(p.h - 1, iy + 1) * p.w;
            const float a = ix >= 0 && iy >= 0 ? (1.f - dy) * (1.f - dx) : 0.f;
            const float b = ix + 1 < p.w && iy >= 0 ? (1.f - dy) * dx : 0.f;
            const float c = ix >= 0 && iy + 1 < p.h ? dy * (1.f - dx) : 0.f;
            const float d = ix + 1 < p.w && iy + 1 < p.h ? dy * dx : 0.f;
            const float modulation = mask ? read_value(mask[k * p.mask_step + pos], p.bf16) : 1.f;
            for (int q = 0; q < p.channels; ++q)
            {
                const T* src = input + q * p.input_step;
                const float value = a * read_value(src[row0 + x0], p.bf16) + b * read_value(src[row0 + x1], p.bf16)
                                    + c * read_value(src[row1 + x0], p.bf16) + d * read_value(src[row1 + x1], p.bf16);
                const float modulated = value * modulation;
#pragma unroll
                for (int t = 0; t < tile; ++t)
                    sum[t] += modulated * read_value(weights[((oc + t) * p.channels + q) * taps + k], p.bf16);
            }
        }
#pragma unroll
        for (int t = 0; t < tile; ++t)
            write_value(output[(oc + t) * p.output_step + pos], p.activation(sum[t]), p.bf16);
    }

    template<typename T, typename W>
    static void launch(const CudaMat& input_blob, const CudaMat& offset, const CudaMat& mask, const CudaMat& weights, const CudaMat& bias,
                       CudaMat& output_blob, const Parameters& p, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        // Preserve parallelism for small feature maps.
        const int tile = output_blob.c % 4 == 0 && p.count >= 65536 ? 4
                         : output_blob.c % 2 == 0 && p.count >= 32768 ? 2 : 1;
        const int blocks_per_grid = (p.count / tile - 1) / threads_per_block + 1;
        const auto kernel = tile == 4 ? deformableconv2d_kernel<T, W, 4>
                                      : tile == 2 ? deformableconv2d_kernel<T, W, 2> : deformableconv2d_kernel<T, W, 1>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            (const T*)input_blob.gpu_data, (const T*)offset.gpu_data, (const T*)mask.gpu_data,
            (const W*)weights.gpu_data, (const float*)bias.gpu_data, (T*)output_blob.gpu_data, p);
    }

    } // namespace

    int deformableconv2d_cuda(
        const DeformableConv2D& layer, const CudaMat& input_blob, const CudaMat& offset, const CudaMat& mask,
        const CudaMat& weights, const CudaMat& bias,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  get_stream returned %d", ret);
            return ret;
        }

        const Activation activation = {layer.activation_type,
                                       layer.activation_params.w > 0 ? layer.activation_params[0] : 0.f,
                                       layer.activation_params.w > 1 ? layer.activation_params[1] : 0.f};
        const int spatial = output_blob.w * output_blob.h;
        const Parameters p = {input_blob.w, input_blob.h, input_blob.c, (int)input_blob.cstep,
                              output_blob.w, spatial, (int)output_blob.cstep, spatial * output_blob.c,
                              layer.kernel_w, layer.kernel_h, layer.stride_w, layer.stride_h, layer.dilation_w, layer.dilation_h,
                              layer.pad_left, layer.pad_top, (int)offset.cstep, (int)mask.cstep, opt.use_bf16_storage, activation};
        const auto submit = input_blob.elemsize == 4u
                                ? (weights.elemsize == 4u ? launch<float, float> : launch<float, unsigned short>)
                                : (weights.elemsize == 4u ? launch<unsigned short, float> : launch<unsigned short, unsigned short>);
        submit(input_blob, offset, mask, weights, bias, output_blob, p, stream);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
