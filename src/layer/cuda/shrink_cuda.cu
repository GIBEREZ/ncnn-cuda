// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "shrink_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __global__ void shrink_inplace_kernel(T* data, int count, int channel_size, size_t cstep, float bias, float lambd)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        size_t offset = i;
        if (cstep != channel_size)
            offset += (i / channel_size) * (cstep - channel_size);

        constexpr bool bf16 = std::is_same<T, unsigned short>::value;
        float x;
        if constexpr (bf16)
            x = __uint_as_float((unsigned int)data[offset] << 16);
        else
            x = data[offset];

        const float y = x < -lambd ? x + bias : x > lambd ? x - bias : 0.f;
        if constexpr (bf16)
            data[offset] = (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        else
            data[offset] = y;
    }

    int shrink_cuda_inplace(CudaMat& input_blob, float bias, float lambd, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Shrink inplace failed  get_stream returned %d", ret);
            return ret;
        }

        const int channel_size = input_blob.w * input_blob.h * input_blob.d;
        const int count = channel_size * input_blob.c;
        const int threads_per_block = 256;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        if (input_blob.elemsize == sizeof(float))
            shrink_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<float*>(input_blob.gpu_data), count, channel_size, input_blob.cstep, bias, lambd);
        else if (input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))
        {
            if (opt.use_bf16_storage)
                shrink_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<unsigned short*>(input_blob.gpu_data), count, channel_size, input_blob.cstep, bias, lambd);
            else
                shrink_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<__half*>(input_blob.gpu_data), count, channel_size, input_blob.cstep, bias, lambd);
        }
        else
        {
            NCNN_LOGE("  *  CUDA Shrink inplace failed  expected FP32, FP16 or BF16 input with matching storage options");
            return -1;
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Shrink inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
