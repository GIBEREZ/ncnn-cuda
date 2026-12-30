// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "bnll_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ T bnll_value(T value)
    {
        constexpr bool bf16 = std::is_same<T, unsigned short>::value;
        float x;
        if constexpr (bf16)
            x = __uint_as_float((unsigned int)value << 16);
        else
            x = (float)value;

        // Keep the exponential argument nonpositive for both signs.
        const float y = fmaxf(x, 0.f) + __logf(1.f + __expf(-fabsf(x)));
        if constexpr (bf16)
            return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        else
            return (T)y;
    }

    template<typename T>
    struct alignas(16) BNLLVector
    {
        static constexpr int lanes = 16 / sizeof(T);
        T v[lanes];
    };

    template<typename T>
    static __global__ void bnll_inplace_kernel(BNLLVector<T>* output, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        BNLLVector<T> values = output[i];
        #pragma unroll
        for (int j = 0; j < BNLLVector<T>::lanes; j++)
            values.v[j] = bnll_value(values.v[j]);
        output[i] = values;
    }

    template<typename T>
    static __global__ void bnll_view_kernel(T* output, int count, int plane, size_t output_step)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        const int j = i - q * plane;
        T& value = output[q * output_step + j];
        value = bnll_value(value);
    }

    template<typename T>
    static void bnll_launch(CudaMat& input_blob, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        if (input_blob.refcount)
        {
            using Vector = BNLLVector<T>;
            const int count = input_blob.total() / Vector::lanes;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            bnll_inplace_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<Vector*>(input_blob.gpu_data), count);
        }
        else
        {
            const int plane = input_blob.w * input_blob.h * input_blob.d;
            const int count = plane * input_blob.c;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            bnll_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<T*>(input_blob.gpu_data), count, plane, input_blob.cstep);
        }
    }

    int bnll_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BNLL inplace failed  get_stream returned %d", ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float))
            bnll_launch<float>(input_blob, stream);
        else if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            bnll_launch<unsigned short>(input_blob, stream);
        else if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            bnll_launch<__half>(input_blob, stream);
        else
        {
            NCNN_LOGE("  *  CUDA BNLL inplace failed  expected FP32, FP16 or BF16 with matching storage options");
            return -1;
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA BNLL inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
