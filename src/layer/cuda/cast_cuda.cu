// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cast_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    template<int from, int to>
    __global__ static void cast_kernel(const void* input, void* output, int count, int channel_size, size_t input_cstep, size_t output_cstep)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        // Element size changes can make the two channel strides different.
        const int q = i / channel_size;
        const int offset = i - q * channel_size;
        const size_t src = q * input_cstep + offset;
        const size_t dst = q * output_cstep + offset;

        float value;
        if constexpr (from == 1)
            value = static_cast<const float*>(input)[src];
        else if constexpr (from == 2)
            value = __half2float(static_cast<const half*>(input)[src]);
        else if constexpr (from == 3)
            value = (float)static_cast<const signed char*>(input)[src];
        else
            value = __uint_as_float((unsigned int)static_cast<const unsigned short*>(input)[src] << 16);

        if constexpr (to == 1)
            static_cast<float*>(output)[dst] = value;
        else if constexpr (to == 2)
            static_cast<half*>(output)[dst] = __float2half(value);
        else if constexpr (to == 3)
            static_cast<signed char*>(output)[dst] = (signed char)__float2int_rz(value);
        else
            static_cast<unsigned short*>(output)[dst] = (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
    }

    template<int from, int to>
    static void launch_cast(const CudaMat& input_blob, CudaMat& output_blob)
    {
        const int channel_size = input_blob.w * input_blob.h * input_blob.d;
        const int count = channel_size * input_blob.c;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        cast_kernel<from, to><<<blocks_per_grid, threads_per_block>>>(
            input_blob.gpu_data, output_blob.gpu_data, count, channel_size, input_blob.cstep, output_blob.cstep);
    }

    int cast_cuda(const CudaMat& input_blob, CudaMat& output_blob, int type_from, int type_to)
    {
        if (type_from == 1 && type_to == 2)
            launch_cast<1, 2>(input_blob, output_blob);
        else if (type_from == 2 && type_to == 1)
            launch_cast<2, 1>(input_blob, output_blob);
        else if (type_from == 3 && type_to == 1)
            launch_cast<3, 1>(input_blob, output_blob);
        else if (type_from == 1 && type_to == 3)
            launch_cast<1, 3>(input_blob, output_blob);
        else if (type_from == 1 && type_to == 4)
            launch_cast<1, 4>(input_blob, output_blob);
        else if (type_from == 4 && type_to == 1)
            launch_cast<4, 1>(input_blob, output_blob);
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
