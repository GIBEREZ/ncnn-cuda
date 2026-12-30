// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise3d_cuda.h"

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
        int w, h, d, input_step;
        int outw, outh, spatial, output_step, count;
        int kw, kh, kd, sw, sh, sd, dw, dh, dd;
        int left, top, front;
        int inputs, outputs;
        float pad_value;
        bool bf16;
        Activation activation;
    };

    // Pointwise products avoid spatial coordinates. Process four contiguous
    // output sites per thread where every channel has a complete vector.
    template<typename T>
    struct alignas(4 * sizeof(T)) Vec4
    {
        T data[4];
    };

    template<typename T, typename W>
    static __global__ void convolutiondepthwise3d_pointwise_kernel(const T* input, const W* weights, const float* bias, T* output, Parameters p)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count / 4)
            return;
        const int oc = index / (p.spatial / 4);
        const int pos = index * 4 - oc * p.spatial;
        input += oc / p.outputs * p.inputs * p.input_step;
        const float b = bias ? bias[oc] : 0.f;
        float acc[4] = {b, b, b, b};
        for (int q = 0; q < p.inputs; ++q)
        {
            const Vec4<T> v = *reinterpret_cast<const Vec4<T>*>(input + q * p.input_step + pos);
            const float weight = read_value(weights[oc * p.inputs + q], p.bf16);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc[j] += read_value(v.data[j], p.bf16) * weight;
        }
        Vec4<T> result;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            write_value(result.data[j], p.activation(acc[j]), p.bf16);
        *reinterpret_cast<Vec4<T>*>(output + oc * p.output_step + pos) = result;
    }

    template<typename T>
    struct alignas(2 * sizeof(T)) Pair
    {
        T lo, hi;
    };

    // Two adjacent depthwise outputs share the center samples of each row.
    // Even output width keeps the stores aligned even with asymmetric padding.
    template<typename T, typename W>
    static __global__ void convolutiondepthwise3d_pairs_kernel(const T* input, const W* weights, const float* bias, T* output, Parameters p)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count / 2)
            return;
        const int oc = index / (p.spatial / 2);
        const int pos = index * 2 - oc * p.spatial;
        const int x = pos % p.outw - p.left;
        const int y = pos / p.outw % p.outh - p.top;
        const int z = pos / (p.outw * p.outh) - p.front;
        input += oc / p.outputs * p.input_step;
        weights += oc * 27;
        float lo = bias ? bias[oc] : 0.f;
        float hi = lo;
#pragma unroll
        for (int row = 0; row < 9; ++row)
        {
            const int iz = z + row / 3;
            const int iy = y + row % 3;
            float v[4] = {p.pad_value, p.pad_value, p.pad_value, p.pad_value};
            if ((unsigned)iz < (unsigned)p.d && (unsigned)iy < (unsigned)p.h)
            {
                const T* src = input + (iz * p.h + iy) * p.w;
#pragma unroll
                for (int dx = 0; dx < 4; ++dx)
                    if ((unsigned)(x + dx) < (unsigned)p.w)
                        v[dx] = read_value(src[x + dx], p.bf16);
            }
#pragma unroll
            for (int dx = 0; dx < 3; ++dx)
            {
                const float w = read_value(weights[row * 3 + dx], p.bf16);
                lo += v[dx] * w;
                hi += v[dx + 1] * w;
            }
        }
        Pair<T> values;
        write_value(values.lo, p.activation(lo), p.bf16);
        write_value(values.hi, p.activation(hi), p.bf16);
        *reinterpret_cast<Pair<T>*>(output + oc * p.output_step + pos) = values;
    }

    // A nonzero S specializes the common 3x3x3 unit-dilation stencil.
    template<typename T, typename W, int S>
    static __global__ void convolutiondepthwise3d_kernel(const T* input, const W* weights, const float* bias, T* output, Parameters p)
    {
        if (S)
        {
            p.kw = p.kh = p.kd = 3;
            p.dw = p.dh = p.dd = 1;
            p.sw = p.sh = p.sd = S;
        }
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count)
            return;
        const int oc = index / p.spatial;
        const int pos = index % p.spatial;
        const int x = pos % p.outw * p.sw - p.left;
        const int y = pos / p.outw % p.outh * p.sh - p.top;
        const int z = pos / (p.outw * p.outh) * p.sd - p.front;
        const int taps = p.kw * p.kh * p.kd;
        input += oc / p.outputs * p.inputs * p.input_step;
        weights += oc * p.inputs * taps;
        float sum = bias ? bias[oc] : 0.f;
        for (int q = 0; q < p.inputs; ++q)
        {
            for (int kz = 0; kz < p.kd; ++kz)
            {
                const int iz = z + kz * p.dd;
                for (int ky = 0; ky < p.kh; ++ky)
                {
                    const int iy = y + ky * p.dh;
                    for (int kx = 0; kx < p.kw; ++kx)
                    {
                        const int ix = x + kx * p.dw;
                        float v = p.pad_value;
                        if ((unsigned)ix < (unsigned)p.w && (unsigned)iy < (unsigned)p.h && (unsigned)iz < (unsigned)p.d)
                            v = read_value(input[q * p.input_step + (iz * p.h + iy) * p.w + ix], p.bf16);
                        const int tap = (kz * p.kh + ky) * p.kw + kx;
                        sum += v * read_value(weights[q * taps + tap], p.bf16);
                    }
                }
            }
        }
        write_value(output[oc * p.output_step + pos], p.activation(sum), p.bf16);
    }

    template<typename T, typename W>
    static void launch(const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias,
                       CudaMat& output_blob, const Parameters& p, cudaStream_t stream)
    {
        const bool pointwise = p.kw == 1 && p.kh == 1 && p.kd == 1 && p.sw == 1 && p.sh == 1 && p.sd == 1
                               && !p.left && !p.top && !p.front && p.outw == p.w && p.outh == p.h && output_blob.d == p.d
                               && p.spatial % 4 == 0;
        const bool cube = p.kw == 3 && p.kh == 3 && p.kd == 3 && p.dw == 1 && p.dh == 1 && p.dd == 1
                          && p.sw == p.sh && p.sw == p.sd;
        const bool pairs = cube && p.sw == 1 && p.inputs == 1 && p.outw % 2 == 0;
        const int threads_per_block = 128;
        const int count = pointwise ? p.count / 4 : pairs ? p.count / 2 : p.count;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        auto kernel = convolutiondepthwise3d_kernel<T, W, 0>;
        if (pointwise)
            kernel = convolutiondepthwise3d_pointwise_kernel<T, W>;
        else if (pairs)
            kernel = convolutiondepthwise3d_pairs_kernel<T, W>;
        else if (cube && p.sw == 1)
            kernel = convolutiondepthwise3d_kernel<T, W, 1>;
        else if (cube && p.sw == 2)
            kernel = convolutiondepthwise3d_kernel<T, W, 2>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            (const T*)input_blob.gpu_data, (const W*)weights.gpu_data, (const float*)bias.gpu_data, (T*)output_blob.gpu_data, p);
    }

    } // namespace

    int convolutiondepthwise3d_cuda(
        const ConvolutionDepthWise3D& layer, const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias,
        int left, int top, int front,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise3D forward failed  get_stream returned %d", ret);
            return ret;
        }

        const Activation activation = {layer.activation_type,
                                       layer.activation_params.w > 0 ? layer.activation_params[0] : 0.f,
                                       layer.activation_params.w > 1 ? layer.activation_params[1] : 0.f};
        const int spatial = output_blob.w * output_blob.h * output_blob.d;
        const Parameters p = {input_blob.w, input_blob.h, input_blob.d, (int)input_blob.cstep,
                              output_blob.w, output_blob.h, spatial, (int)output_blob.cstep, spatial * output_blob.c,
                              layer.kernel_w, layer.kernel_h, layer.kernel_d, layer.stride_w, layer.stride_h, layer.stride_d,
                              layer.dilation_w, layer.dilation_h, layer.dilation_d, left, top, front,
                              input_blob.c / layer.group, output_blob.c / layer.group, layer.pad_value, opt.use_bf16_storage, activation};
        const auto submit = input_blob.elemsize == 4u
                                ? (weights.elemsize == 4u ? launch<float, float> : launch<float, unsigned short>)
                                : (weights.elemsize == 4u ? launch<unsigned short, float> : launch<unsigned short, unsigned short>);
        submit(input_blob, weights, bias, output_blob, p, stream);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise3D forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
