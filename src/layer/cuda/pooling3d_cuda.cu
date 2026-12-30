// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling3d_cuda.h"

#if NCNN_CUDA

#include "command.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <type_traits>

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

    static __device__ __forceinline__ int read_value(signed char code, bool)
    {
        return code;
    }

    static __device__ __forceinline__ void write_value(signed char& dst, int code, bool)
    {
        dst = (signed char)code;
    }

    // Max selects an input code unchanged. A fully padded window selects -128.
    template<typename T>
    static __device__ __forceinline__ auto initial(bool average)
    {
        if constexpr (std::is_same<T, signed char>::value)
            return -128;
        else
            return average ? 0.f : -FLT_MAX;
    }

    struct Axis
    {
        int input, output, kernel, stride;
        int origin, valid_begin, valid_end;
    };

    struct Range
    {
        int begin, end, count;
    };

    static __device__ __forceinline__ Range bounds(Axis a, int index, bool adaptive, bool exclude)
    {
        if (adaptive)
        {
            const int begin = (int)((int64_t)index * a.input / a.output);
            const int end = (int)(((int64_t)(index + 1) * a.input + a.output - 1) / a.output);
            return {begin, end, end - begin};
        }
        int begin = index * a.stride;
        int end = begin + a.kernel;
        // The CPU counts declared padding separately from the generated SAME border.
        if (exclude)
        {
            begin = max(begin, a.valid_begin);
            end = min(end, a.valid_end);
        }
        return {max(0, begin - a.origin), min(a.input, end - a.origin), max(0, end - begin)};
    }

    struct Parameters
    {
        Axis x, y, z;
        int input_step, output_step, spatial, count;
        bool average, global, adaptive, exclude, bf16;
    };

    template<bool average>
    static __device__ __forceinline__ float combine(float a, float b)
    {
        return average ? a + b : fmaxf(a, b);
    }

    template<bool average>
    static __device__ __forceinline__ int combine(int a, int b)
    {
        return max(a, b);
    }

    template<bool average, typename V>
    static __device__ __forceinline__ V reduce_warp(V v)
    {
#if __CUDA_ARCH__ >= 800
        if constexpr (std::is_same<V, int>::value)
            return __reduce_max_sync(0xffffffffu, v);
#endif
#pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            v = combine<average>(v, __shfl_down_sync(0xffffffffu, v, delta));
        return v;
    }

    // One block per channel. Only logical input elements participate in the reduction.
    template<typename T, bool average>
    static __global__ void pooling3d_global_kernel(const T* input, T* output, Parameters p)
    {
        auto v = initial<T>(average);
        __shared__ decltype(v) partial[8];
        const int size = p.x.input * p.y.input * p.z.input;
        input += blockIdx.x * p.input_step;
        for (unsigned i = threadIdx.x; i < (unsigned)size; i += blockDim.x)
            v = combine<average>(v, read_value(input[i], p.bf16));
        v = reduce_warp<average>(v);
        if ((threadIdx.x & 31) == 0)
            partial[threadIdx.x >> 5] = v;
        __syncthreads();
        if (threadIdx.x < 32)
        {
            v = threadIdx.x < 8 ? partial[threadIdx.x] : initial<T>(average);
            v = reduce_warp<average>(v);
            if (threadIdx.x == 0)
                write_value(output[blockIdx.x], average ? v / size : v, p.bf16);
        }
    }

    template<typename T>
    struct alignas(sizeof(T) * 2) Pair
    {
        T a, b;
    };

    // Even input width and zero border guarantee pair-aligned row starts.
    template<typename T, bool average>
    static __global__ void pooling3d_pairs_kernel(const T* input, T* output, Parameters p)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count)
            return;
        const int q = index / p.spatial;
        const int pos = index % p.spatial;
        const int z = pos / (p.x.output * p.y.output);
        const int y = pos / p.x.output % p.y.output;
        const int x = pos % p.x.output;
        input += q * p.input_step + ((z * p.y.input + y) * p.x.input + x) * 2;
        auto value = initial<T>(average);
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int step = ((i / 2) * p.y.input + (i % 2)) * p.x.input;
            const Pair<T> v = *reinterpret_cast<const Pair<T>*>(input + step);
            value = combine<average>(value, read_value(v.a, p.bf16));
            value = combine<average>(value, read_value(v.b, p.bf16));
        }
        if constexpr (average)
            value *= 0.125f;
        write_value(output[q * p.output_step + pos], value, p.bf16);
    }

    template<typename T, bool cube>
    static __global__ void pooling3d_kernel(const T* input, T* output, Parameters p)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count)
            return;
        const int channel = index / p.spatial;
        const int pos = index % p.spatial;
        input += channel * p.input_step;
        const bool average = !std::is_same<T, signed char>::value && p.average;
        auto value = initial<T>(average);
        const Range x = bounds(p.x, pos % p.x.output, p.adaptive, p.exclude);
        const Range y = bounds(p.y, pos / p.x.output % p.y.output, p.adaptive, p.exclude);
        const Range z = bounds(p.z, pos / (p.x.output * p.y.output), p.adaptive, p.exclude);
        const int depth = cube ? 3 : z.end - z.begin;
        const int height = cube ? 3 : y.end - y.begin;
        const int width = cube ? 3 : x.end - x.begin;
        for (int dz = 0; dz < depth; ++dz)
        {
            if (cube && z.begin + dz >= z.end)
                continue;
            for (int dy = 0; dy < height; ++dy)
            {
                if (cube && y.begin + dy >= y.end)
                    continue;
                const T* row = input + ((z.begin + dz) * p.y.input + y.begin + dy) * p.x.input;
                for (int dx = 0; dx < width; ++dx)
                {
                    if (cube && x.begin + dx >= x.end)
                        continue;
                    const auto v = read_value(row[x.begin + dx], p.bf16);
                    value = average ? value + v : combine<false>(value, v);
                }
            }
        }
        if (average)
            value = p.adaptive ? value / y.count / x.count / z.count : value / (x.count * y.count * z.count);
        write_value(output[channel * p.output_step + pos], value, p.bf16);
    }

#if NCNN_INT8
    // An eight-byte input span produces four adjacent signed maxima.
    // Divisibility keeps both the input and output row starts aligned.
    static __global__ void pooling3d_packed_int8_kernel(const signed char* input, signed char* output, Parameters p)
    {
        const int index = blockIdx.x * blockDim.x + threadIdx.x;
        if (index >= p.count / 4)
            return;
        const int spatial = p.spatial / 4;
        const int q = index / spatial;
        const int pos = index % spatial;
        const int row = pos / (p.x.output / 4);
        const int z = row / p.y.output;
        const int y = row % p.y.output;
        const int x = pos % (p.x.output / 4);
        input += q * p.input_step + ((z * p.y.input + y) * p.x.input * 2 + x * 8);
        unsigned value = 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int step = ((i / 2) * p.y.input + (i % 2)) * p.x.input;
            const uint2 v = *reinterpret_cast<const uint2*>(input + step);
            const unsigned even = __byte_perm(v.x, v.y, 0x6420);
            const unsigned odd = __byte_perm(v.x, v.y, 0x7531);
            value = __vmaxs4(value, __vmaxs4(even, odd));
        }
        reinterpret_cast<unsigned*>(output + q * p.output_step)[pos] = value;
    }
#endif

    static bool pair_axis(const Axis& a)
    {
        return a.kernel == 2 && a.stride == 2 && a.origin == 0 && a.input % 2 == 0 && a.output == a.input / 2
               && a.valid_begin == 0 && a.valid_end == a.input;
    }

    template<typename T>
    static void launch(const T* input, T* output, const Parameters& p, cudaStream_t stream)
    {
        const int threads_per_block = 256;
        if (p.global)
        {
            auto kernel = pooling3d_global_kernel<T, false>;
            if constexpr (!std::is_same<T, signed char>::value)
                if (p.average)
                    kernel = pooling3d_global_kernel<T, true>;
            kernel<<<p.count, threads_per_block, 0, stream>>>(input, output, p);
            return;
        }

        const int blocks_per_grid = (p.count - 1) / threads_per_block + 1;
        if (!p.adaptive && pair_axis(p.x) && pair_axis(p.y) && pair_axis(p.z))
        {
#if NCNN_INT8
            if constexpr (std::is_same<T, signed char>::value)
            {
                if (p.x.input % 8 == 0)
                {
                    const int packed_blocks = (p.count / 4 - 1) / threads_per_block + 1;
                    pooling3d_packed_int8_kernel<<<packed_blocks, threads_per_block, 0, stream>>>(input, output, p);
                    return;
                }
            }
#endif
            auto kernel = pooling3d_pairs_kernel<T, false>;
            if constexpr (!std::is_same<T, signed char>::value)
                if (p.average)
                    kernel = pooling3d_pairs_kernel<T, true>;
            kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p);
            return;
        }
        const bool cube = !p.adaptive && p.x.kernel == 3 && p.y.kernel == 3 && p.z.kernel == 3;
        const auto kernel = cube ? pooling3d_kernel<T, true> : pooling3d_kernel<T, false>;
        kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p);
    }

    } // namespace

    int pooling3d_cuda(
        const Pooling3D& layer, const CudaMat& input_blob, const Pooling3DCudaWindow& window,
        CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Pooling3D forward failed  get_stream returned %d", ret);
            return ret;
        }

        const Axis w = {input_blob.w, output_blob.w, layer.kernel_w, layer.stride_w, window.left, layer.pad_left,
                        layer.pad_mode == 0 ? layer.pad_left + input_blob.w : window.padded_w - layer.pad_right};
        const Axis h = {input_blob.h, output_blob.h, layer.kernel_h, layer.stride_h, window.top, layer.pad_top,
                        layer.pad_mode == 0 ? layer.pad_top + input_blob.h : window.padded_h - layer.pad_bottom};
        const Axis d = {input_blob.d, output_blob.d, layer.kernel_d, layer.stride_d, window.front, layer.pad_front,
                        layer.pad_mode == 0 ? layer.pad_front + input_blob.d : window.padded_d - layer.pad_behind};
        const int spatial = layer.global_pooling ? 1 : output_blob.w * output_blob.h * output_blob.d;
        const int count = spatial * input_blob.c;
        const bool average = layer.pooling_type == Pooling3D::PoolMethod_AVE;
        const Parameters p = {w, h, d, (int)input_blob.cstep, (int)output_blob.cstep, spatial, count,
                              average, layer.global_pooling != 0, layer.adaptive_pooling != 0,
                              average && !layer.avgpool_count_include_pad, opt.use_bf16_storage};
        if (input_blob.elemsize == 4u)
            launch((const float*)input_blob.gpu_data, (float*)output_blob.gpu_data, p, stream);
#if NCNN_INT8
        else if (input_blob.elemsize == 1u)
            launch((const signed char*)input_blob.gpu_data, (signed char*)output_blob.gpu_data, p, stream);
#endif
        else
            launch((const unsigned short*)input_blob.gpu_data, (unsigned short*)output_blob.gpu_data, p, stream);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Pooling3D forward failed  kernel launch failed  %s", cudaGetErrorString(status));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
