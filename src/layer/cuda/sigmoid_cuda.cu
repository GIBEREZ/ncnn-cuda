// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "sigmoid_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <type_traits>

namespace ncnn {

    template<typename T>
    static __device__ __forceinline__ T sigmoid_value(T value)
    {
        constexpr bool bf16 = std::is_same<T, unsigned short>::value;
        constexpr bool fp16 = std::is_same<T, __half>::value;
        float x;
        if constexpr (bf16)
            x = __uint_as_float((unsigned int)value << 16);
        else if constexpr (fp16)
            x = __half2float(value);
        else
            x = value;

        // Match the CPU clamp before evaluating the sigmoid in FP32.
        x = fmaxf(-88.3762626647949f, fminf(88.3762626647949f, x));
        const float y = __frcp_rn(1.f + __expf(-x));

        if constexpr (bf16)
            return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
        else if constexpr (fp16)
            return __float2half_rn(y);
        else
            return y;
    }

    template<typename T>
    struct alignas(16) SigmoidVector
    {
        static constexpr int lanes = 16 / sizeof(T);
        T data[lanes];
    };

    template<typename T>
    static __global__ void sigmoid_kernel(const SigmoidVector<T>* input_blob, SigmoidVector<T>* output_blob, int count)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        SigmoidVector<T> v = input_blob[i];
        #pragma unroll
        for (int j = 0; j < SigmoidVector<T>::lanes; ++j)
            v.data[j] = sigmoid_value(v.data[j]);
        output_blob[i] = v;
    }

    template<typename T>
    static __global__ void sigmoid_view_kernel(const T* input_blob, T* output_blob, int count, int channel_size,
                                              size_t input_cstep, size_t output_cstep)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / channel_size;
        const int j = i - q * channel_size;
        output_blob[q * output_cstep + j] = sigmoid_value(input_blob[q * input_cstep + j]);
    }

    template<typename T>
    static int sigmoid_launch(const CudaMat& input_blob, CudaMat& output_blob, const char* path, cudaStream_t stream)
    {
        // Only full CudaMat allocations own the aligned padding in every channel.
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep)
        {
            using Vector = SigmoidVector<T>;
            const int count = input_blob.total() / Vector::lanes;
            const int threads_per_block = count < 8192 ? 64 : 128;
            const int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
            sigmoid_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const Vector*>(input_blob.gpu_data),
                                                                   static_cast<Vector*>(output_blob.gpu_data), count);
        }
        else
        {
            // Views can start at a scalar offset and have no trailing padding.
            const int channel_size = input_blob.w * input_blob.h * input_blob.d;
            const int count = channel_size * input_blob.c;
            const int threads_per_block = 256;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            sigmoid_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const T*>(input_blob.gpu_data),
                                                                        static_cast<T*>(output_blob.gpu_data), count, channel_size,
                                                                        input_blob.cstep, output_blob.cstep);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Sigmoid %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    static int sigmoid_dispatch(const CudaMat& input_blob, CudaMat& output_blob, const char* path, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Sigmoid %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float) && output_blob.elemsize == sizeof(float))
            return sigmoid_launch<float>(input_blob, output_blob, path, stream);
        if (input_blob.elemsize == 2u && output_blob.elemsize == 2u)
        {
            if (opt.use_bf16_storage)
                return sigmoid_launch<unsigned short>(input_blob, output_blob, path, stream);
            if (opt.use_fp16_storage)
                return sigmoid_launch<__half>(input_blob, output_blob, path, stream);
        }

        NCNN_LOGE("  *  CUDA Sigmoid %s failed  expected FP32, FP16 or BF16 tensors with matching storage options", path);
        return -1;
    }

    int sigmoid_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt)
    {
        return sigmoid_dispatch(input_blob, output_blob, "forward", cmd, opt);
    }

    int sigmoid_cuda_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt)
    {
        return sigmoid_dispatch(input_blob, input_blob, "inplace", cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
