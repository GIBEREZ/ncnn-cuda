// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "absval_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ T absval_apply(T value)
    {
        // Match the CPU comparison, including its preservation of negative zero.
        if constexpr (std::is_same<T, unsigned short>::value)
        {
            const float x = __uint_as_float((unsigned int)value << 16);
            const float y = x < 0.f ? -x : x;
            // Negation of a BF16 input is exact, so the low 16 bits are still zero.
            return (unsigned short)(__float_as_uint(y) >> 16);
        }
        else
        {
            const float x = value;
            return x < 0.f ? -x : x;
        }
    }

    template<typename T>
    struct alignas(16) AbsValPack
    {
        static constexpr int lanes = 16 / sizeof(T);
        T values[lanes];
    };

    template<typename T>
    static __global__ void absval_inplace_kernel(AbsValPack<T>* data, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        AbsValPack<T> v = data[i];
        #pragma unroll
        for (int k = 0; k < AbsValPack<T>::lanes; ++k)
            v.values[k] = absval_apply(v.values[k]);
        data[i] = v;
    }

    template<typename T>
    static __global__ void absval_inplace_strided_kernel(T* data, int count, int channel_size, size_t cstep)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        size_t offset = i;
        if (cstep != channel_size)
            offset += (i / channel_size) * (cstep - channel_size);
        data[offset] = absval_apply(data[offset]);
    }

    template<typename T>
    static int absval_launch(CudaMat& input_blob, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        if (input_blob.refcount)
        {
            // Full CudaMat allocations own their 16-byte channel padding.
            const int count = input_blob.total() / AbsValPack<T>::lanes;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            absval_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<AbsValPack<T>*>(input_blob.gpu_data), count);
        }
        else
        {
            // Borrowed views can start at a scalar offset and share channel gaps.
            const int channel_size = input_blob.w * input_blob.h * input_blob.d;
            const int count = channel_size * input_blob.c;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            absval_inplace_strided_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<T*>(input_blob.gpu_data), count, channel_size, input_blob.cstep);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA AbsVal inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    int absval_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA AbsVal inplace failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
            return absval_launch<float>(input_blob, stream);
        if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            return absval_launch<unsigned short>(input_blob, stream);
        if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            return absval_launch<__half>(input_blob, stream);

        NCNN_LOGE("  *  CUDA AbsVal inplace failed  expected FP32, FP16 or BF16 input with matching storage options");
        return -1;
    }

} // namespace ncnn

#endif // NCNN_CUDA
