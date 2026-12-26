// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cast_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <stdint.h>
#include <type_traits>

namespace ncnn {

    template<int type>
    using CastScalar = std::conditional_t<type == 1, float, std::conditional_t<type == 3, signed char, unsigned short> >;

    template<int type>
    using CastVector = std::conditional_t<type == 1, float4, std::conditional_t<type == 3, char4, ushort4> >;

    template<int from, int to>
    __device__ static __forceinline__ CastScalar<to> cast_value(CastScalar<from> value)
    {
        if constexpr (from == 2)
            return __half2float(__ushort_as_half(value));
        else if constexpr (from == 3)
            return (float)value;
        else if constexpr (from == 4)
            return __uint_as_float((unsigned int)value << 16);
        else if constexpr (to == 2)
        {
            // NCNN rounds halfway cases away from zero and flushes values
            // below the smallest normal half to signed zero.
            const unsigned int bits = __float_as_uint(value);
            const unsigned int magnitude = bits & 0x7fffffffu;
            const unsigned int sign = (bits >> 16) & 0x8000u;
            if (magnitude < 0x38800000u)
                return (unsigned short)sign;
            if (magnitude >= 0x47800000u)
                return (unsigned short)(sign | (magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u));
            return (unsigned short)(sign | ((magnitude - (112u << 23) + 0x1000u) >> 13));
        }
        else if constexpr (to == 3)
            return (signed char)__float2int_rz(value);
        else
            return (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
    }

    template<int from, int to>
    __global__ static void cast_kernel(const CastScalar<from>* __restrict__ input, CastScalar<to>* __restrict__ output,
                                       int channel_size, size_t input_cstep, size_t output_cstep)
    {
        const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
        if (i >= channel_size)
            return;

        input += blockIdx.y * input_cstep;
        output += blockIdx.y * output_cstep;
        if (i <= channel_size - 4)
        {
            const CastVector<from> x = *reinterpret_cast<const CastVector<from>*>(input + i);
            const CastVector<to> y = {cast_value<from, to>(x.x), cast_value<from, to>(x.y),
                                      cast_value<from, to>(x.z), cast_value<from, to>(x.w)};
            *reinterpret_cast<CastVector<to>*>(output + i) = y;
        }
        else
        {
            // Neither tensor's channel padding is part of the conversion.
            for (int j = i; j < channel_size; ++j)
                output[j] = cast_value<from, to>(input[j]);
        }
    }

    template<int from, int to>
    __global__ static void cast_scalar_kernel(const CastScalar<from>* input, CastScalar<to>* output,
                                              int count, int channel_size, size_t input_cstep, size_t output_cstep)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        const int q = channel_size == 1 ? i : i / channel_size;
        const int offset = i - q * channel_size;
        output[q * output_cstep + offset] = cast_value<from, to>(input[q * input_cstep + offset]);
    }

    template<int from, int to>
    static void launch_cast(const CudaMat& input_blob, CudaMat& output_blob, cudaStream_t stream)
    {
        const CastScalar<from>* input = static_cast<const CastScalar<from>*>(input_blob.gpu_data);
        CastScalar<to>* output = static_cast<CastScalar<to>*>(output_blob.gpu_data);
        const int plane = input_blob.w * input_blob.h * input_blob.d;
        const int count = plane * input_blob.c;
        const bool dense = input_blob.c == 1 || (input_blob.cstep == (size_t)plane && output_blob.cstep == (size_t)plane);
        const int channels = dense ? 1 : input_blob.c;
        const int channel_size = dense ? count : plane;
        // Owned allocations are aligned. A borrowed view may start at an
        // arbitrary scalar, and a nonstandard stride can misalign later channels.
        const bool aligned = (input_blob.refcount || (uintptr_t)input % alignof(CastVector<from>) == 0)
                             && (output_blob.refcount || (uintptr_t)output % alignof(CastVector<to>) == 0)
                             && (dense || ((input_blob.cstep | output_blob.cstep) & 3) == 0);
        const int threads_per_block = 128;
        if (aligned && channels <= 65535 && (dense || channel_size >= 64))
        {
            // Flatten contiguous tensors. Otherwise select the channel with
            // grid.y so vector threads do not need a variable integer divide.
            const dim3 blocks_per_grid(1 + (channel_size - 1) / (4 * threads_per_block), channels);
            cast_kernel<from, to><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, channel_size, input_blob.cstep, output_blob.cstep);
        }
        else
        {
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            cast_scalar_kernel<from, to><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                input, output, count, channel_size, input_blob.cstep, output_blob.cstep);
        }
    }

    int cast_cuda(const CudaMat& input_blob, CudaMat& output_blob, int type_from, int type_to, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  get_stream returned %d", ret);
            return ret;
        }

        if (type_from == 1 && type_to == 2)
            launch_cast<1, 2>(input_blob, output_blob, stream);
        else if (type_from == 2 && type_to == 1)
            launch_cast<2, 1>(input_blob, output_blob, stream);
        else if (type_from == 3 && type_to == 1)
            launch_cast<3, 1>(input_blob, output_blob, stream);
        else if (type_from == 1 && type_to == 3)
            launch_cast<1, 3>(input_blob, output_blob, stream);
        else if (type_from == 1 && type_to == 4)
            launch_cast<1, 4>(input_blob, output_blob, stream);
        else if (type_from == 4 && type_to == 1)
            launch_cast<4, 1>(input_blob, output_blob, stream);
        else
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  unsupported conversion %d to %d", type_from, type_to);
            return -1;
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Cast forward failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
