// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolutiondepthwise1d_cuda.h"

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
        int w, outw, count, kernel, stride, dilation, left;
        int inputs, outputs, weight_step, weight_depth;
        int bias_size, bias_step;
        int divisor, tap_step, input_step;
        bool dynamic, bf16;
        Activation activation;
    };

    template<typename T>
    static __device__ __forceinline__ float read_bias(const void* bias, int oc, const Parameters& p)
    {
        if (!bias)
            return 0.f;
        if (!p.dynamic)
            return ((const float*)bias)[oc];

        const int j = p.bias_size == p.bias_step || oc < p.bias_size
                          ? oc : oc / p.bias_size * p.bias_step + oc % p.bias_size;
        return read_value(((const T*)bias)[j], p.bf16);
    }

    template<typename T>
    struct alignas(2 * sizeof(T)) Pair
    {
        T a, b;
    };

    // For a three-tap depthwise filter, a stride-two output pair needs the
    // center sample and just one neighbor. Cropping decides which neighbor.
    template<typename T, typename W>
    static __global__ void deconvolutiondepthwise1d_pair_kernel(const T* input, const W* weights, const void* bias, T* output, Parameters p)
    {
        const int pair = blockIdx.x * blockDim.x + threadIdx.x;
        if (pair >= p.outw / 2)
            return;

        const int oc = blockIdx.y;
        input += oc * p.w;
        weights += oc * p.weight_step;
        const int j = pair + (p.left >> 1);
        const bool odd = (p.left & 1) != 0;
        const int neighbor = j + (odd ? 1 : -1);
        const float center = j < p.w ? read_value(input[j], p.bf16) : 0.f;
        const float side = (unsigned)neighbor < (unsigned)p.w ? read_value(input[neighbor], p.bf16) : 0.f;
        const float b = read_bias<T>(bias, oc, p);
        float even = b + (odd ? center : side) * read_value(weights[2], p.bf16);
        even += (odd ? side : center) * read_value(weights[0], p.bf16);
        const float middle = b + center * read_value(weights[1], p.bf16);
        Pair<T> values;
        write_value(values.a, p.activation(odd ? middle : even), p.bf16);
        write_value(values.b, p.activation(odd ? even : middle), p.bf16);
        reinterpret_cast<Pair<T>*>(output)[oc * (p.outw / 2) + pair] = values;
    }

    // Solve x = ix * stride + k * dilation once per output. Matching taps
    // decrease by stride / gcd while the input index increases by dilation / gcd.
    // This preserves the CPU input-major summation order.
    static __device__ __forceinline__ int first_tap(int x, int& ix, const Parameters& p)
    {
        const int last = p.kernel - 1;
        if (p.stride == 1)
        {
            ix = x - last * p.dilation;
            return last;
        }
        if (p.stride == 2 && p.dilation == 1)
        {
            const int k = last - ((last - x) & 1);
            ix = (x - k) >> 1;
            return k;
        }
        if (p.divisor != 1 && x % p.divisor != 0)
            return -1;
        int k = last;
        int distance = x - k * p.dilation;
        while (distance % p.stride != 0)
        {
            if (k == 0)
                return -1;
            --k;
            distance += p.dilation;
        }
        ix = distance / p.stride;
        return k;
    }

    // A block stays on one row. Filter reads are warp-uniform and each input
    // tap is read by neighboring lanes from consecutive spatial positions.
    template<typename T, typename W>
    static __global__ void deconvolutiondepthwise1d_depthwise_kernel(const T* input, const W* weights, const void* bias, T* output, Parameters p)
    {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        if (x >= p.outw)
            return;
        const int oc = blockIdx.y;
        input += oc * p.w;
        weights += oc * p.weight_step;
        float value = read_bias<T>(bias, oc, p);
        int ix = 0;
        for (int k = first_tap(x + p.left, ix, p); k >= 0; k -= p.tap_step, ix += p.input_step)
        {
            if ((unsigned)ix < (unsigned)p.w)
                value += read_value(input[ix], p.bf16) * read_value(weights[k], p.bf16);
        }
        write_value(output[oc * p.outw + x], p.activation(value), p.bf16);
    }

    // Adjacent output channels within the same group share each input sample.
    // Dynamic filters are input-major, while static filters are output-major.
    template<typename T, typename W, int tile>
    static __global__ void deconvolutiondepthwise1d_grouped_kernel(const T* input, const W* weights, const void* bias, T* output, Parameters p)
    {
        const int x = blockIdx.x * blockDim.x + threadIdx.x;
        if (x >= p.outw)
            return;
        const int oc = blockIdx.y * tile;
        const int first = oc / p.outputs * p.inputs;
        const int channel_step = p.dynamic ? p.kernel : p.inputs * p.kernel;
        input += first * p.w;
        weights += p.dynamic ? first * p.weight_step + oc % p.outputs * p.kernel : oc * channel_step;
        float sums[tile];
#pragma unroll
        for (int i = 0; i < tile; ++i)
            sums[i] = read_bias<T>(bias, oc + i, p);

        int ix = 0;
        for (int k = first_tap(x + p.left, ix, p); k >= 0; k -= p.tap_step, ix += p.input_step)
        {
            if ((unsigned)ix >= (unsigned)p.w)
                continue;
#pragma unroll 4
            for (int q = 0; q < p.inputs; ++q)
            {
                const float sample = read_value(input[q * p.w + ix], p.bf16);
                const W* filter = weights + q * p.weight_step + k;
#pragma unroll
                for (int i = 0; i < tile; ++i)
                    sums[i] += sample * read_value(filter[i * channel_step], p.bf16);
            }
        }
#pragma unroll
        for (int i = 0; i < tile; ++i)
            write_value(output[(oc + i) * p.outw + x], p.activation(sums[i]), p.bf16);
    }

    // Compact rows and multi-depth filter views retain the general gather.
    template<typename T, typename W>
    static __global__ void deconvolutiondepthwise1d_kernel(const T* input, const W* weights, const void* bias, T* output, Parameters p)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count)
            return;
        const int oc = index / p.outw;
        const int x = index % p.outw + p.left;
        const int first = oc / p.outputs * p.inputs;
        float sum = read_bias<T>(bias, oc, p);

        // Dynamic filters are indexed by input channel, then local output channel.
        // Respect cstep directly instead of transposing to temporary storage.
        const int base = p.weight_depth > 1 ? 0 : p.dynamic ? first * p.weight_step + oc % p.outputs * p.kernel : oc * p.inputs * p.kernel;
        for (int k = p.kernel - 1; k >= 0; --k)
        {
            const int ix = x - k * p.dilation;
            if (ix < 0 || ix % p.stride != 0 || ix / p.stride >= p.w)
                continue;
            for (int q = 0; q < p.inputs; ++q)
            {
                const float v = read_value(input[(first + q) * p.w + ix / p.stride], p.bf16);
                int offset;
                if (p.weight_depth > 1)
                {
                    const int channel = (first + q) / p.weight_depth;
                    const int depth = (first + q) % p.weight_depth;
                    offset = channel * p.weight_step + (depth * p.outputs + oc % p.outputs) * p.kernel;
                }
                else
                    offset = base + q * p.weight_step;
                sum += v * read_value(weights[offset + k], p.bf16);
            }
        }
        write_value(output[index], p.activation(sum), p.bf16);
    }

    template<typename T, typename W>
    static void launch(const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias,
                       CudaMat& output_blob, const Parameters& p, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        const int channels = output_blob.h;
        auto kernel = deconvolutiondepthwise1d_kernel<T, W>;
        dim3 blocks_per_grid((p.count - 1) / threads_per_block + 1);
        // A row needs at least one warp of work and one addressable y block.
        if (p.outw >= 32 && channels <= 65535 && p.weight_depth == 1)
        {
            int width = p.outw;
            int rows = channels;
            if (p.inputs == 1 && p.outputs == 1)
            {
                if (p.kernel == 3 && p.dilation == 1 && p.stride == 2 && p.outw >= 64 && p.outw % 2 == 0)
                {
                    width /= 2;
                    kernel = deconvolutiondepthwise1d_pair_kernel<T, W>;
                }
                else
                    kernel = deconvolutiondepthwise1d_depthwise_kernel<T, W>;
            }
            else if (p.inputs >= 4 && p.outputs % 2 == 0)
            {
                rows /= 2;
                kernel = deconvolutiondepthwise1d_grouped_kernel<T, W, 2>;
            }
            else
                kernel = deconvolutiondepthwise1d_grouped_kernel<T, W, 1>;
            blocks_per_grid = dim3((width - 1) / threads_per_block + 1, rows);
        }
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
            (const T*)input_blob.gpu_data, (const W*)weights.gpu_data, bias.gpu_data, (T*)output_blob.gpu_data, p);
    }

    } // namespace

    int deconvolutiondepthwise1d_cuda(
        const DeconvolutionDepthWise1D& layer, const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias, int left,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise1D forward failed  get_stream returned %d", ret);
            return ret;
        }

        const Activation activation = {layer.activation_type,
                                       layer.activation_params.w > 0 ? layer.activation_params[0] : 0.f,
                                       layer.activation_params.w > 1 ? layer.activation_params[1] : 0.f};
        int divisor = layer.stride_w;
        for (int b = layer.dilation_w; b != 0;)
        {
            const int remainder = divisor % b;
            divisor = b;
            b = remainder;
        }
        const Parameters p = {input_blob.w, output_blob.w, output_blob.w * output_blob.h,
                              layer.dynamic_weight ? weights.w : layer.kernel_w, layer.stride_w, layer.dilation_w, left,
                              input_blob.h / layer.group, output_blob.h / layer.group,
                              layer.dynamic_weight ? (int)weights.cstep : layer.kernel_w, weights.d,
                              bias.w * bias.h * bias.d, (int)bias.cstep,
                              divisor, layer.stride_w / divisor, layer.dilation_w / divisor,
                              layer.dynamic_weight != 0, opt.use_bf16_storage, activation};
        const auto submit = input_blob.elemsize == 4u
                                ? (weights.elemsize == 4u ? launch<float, float> : launch<float, unsigned short>)
                                : (weights.elemsize == 4u ? launch<unsigned short, float> : launch<unsigned short, unsigned short>);
        submit(input_blob, weights, bias, output_blob, p, stream);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise1D forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
