// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "clip_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

    static __device__ __forceinline__ float clip_value(float x, float min, float max)
    {
        return fminf(fmaxf(x, min), max);
    }

    // Compare against the original FP32 bounds before rounding to storage.
    static __device__ __forceinline__ __half clip_value(__half value, float min, float max)
    {
        const float x = __half2float(value);
        const float clipped = x < min ? min : x;
        return __float2half_rn(clipped > max ? max : clipped);
    }

    static __device__ __forceinline__ unsigned short clip_value(unsigned short value, float min, float max)
    {
        const float x = __uint_as_float((unsigned int)value << 16);
        const float clipped = x < min ? min : x;
        const float y = clipped > max ? max : clipped;
        return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
    }

    template<typename T>
    struct alignas(16) ClipVector
    {
        static constexpr int lanes = 16 / sizeof(T);
        T data[lanes];
    };

    template<typename T>
    static __global__ void clip_kernel(const ClipVector<T>* input_blob, ClipVector<T>* output_blob, int count, float min, float max)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        ClipVector<T> v = input_blob[i];
        #pragma unroll
        for (int j = 0; j < ClipVector<T>::lanes; j++)
            v.data[j] = clip_value(v.data[j], min, max);
        output_blob[i] = v;
    }

    template<typename T>
    static __global__ void clip_view_kernel(const T* input_blob, T* output_blob, int count, int channel_size,
                                           size_t input_cstep, size_t output_cstep, float min, float max)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / channel_size;
        const int j = i - q * channel_size;
        output_blob[q * output_cstep + j] = clip_value(input_blob[q * input_cstep + j], min, max);
    }

    template<typename T>
    static int clip_launch(const CudaMat& input_blob, CudaMat& output_blob, float min, float max, const char* path, cudaStream_t stream)
    {
        // Full CudaMat allocations own the padding up to each 16-byte boundary.
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep)
        {
            using Vector = ClipVector<T>;
            const int count = input_blob.total() / Vector::lanes;
            const int threads_per_block = count < 8192 ? 64 : 128;
            const int blocks_per_grid = (count + threads_per_block - 1) / threads_per_block;
            clip_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const Vector*>(input_blob.gpu_data),
                                                                static_cast<Vector*>(output_blob.gpu_data), count, min, max);
        }
        else
        {
            // Views may be unaligned or share their channel gaps with other data.
            const int channel_size = input_blob.w * input_blob.h * input_blob.d;
            const int count = channel_size * input_blob.c;
            const int threads_per_block = 256;
            const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
            clip_view_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const T*>(input_blob.gpu_data),
                                                                     static_cast<T*>(output_blob.gpu_data), count, channel_size,
                                                                     input_blob.cstep, output_blob.cstep, min, max);
        }

        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Clip %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    static int clip_dispatch(const CudaMat& input_blob, CudaMat& output_blob, float min, float max, const char* path, CudaCompute& cmd, const Option& opt)
    {
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Clip %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (input_blob.elemsize == sizeof(float) && output_blob.elemsize == sizeof(float))
            return clip_launch<float>(input_blob, output_blob, min, max, path, stream);
        if (input_blob.elemsize == 2u && output_blob.elemsize == 2u)
        {
            if (opt.use_bf16_storage)
                return clip_launch<unsigned short>(input_blob, output_blob, min, max, path, stream);
            if (opt.use_fp16_storage)
                return clip_launch<__half>(input_blob, output_blob, min, max, path, stream);
        }

        NCNN_LOGE("  *  CUDA Clip %s failed  expected FP32, FP16 or BF16 tensors with matching storage options", path);
        return -1;
    }

    int clip_cuda(const CudaMat& input_blob, CudaMat& output_blob, float min, float max, CudaCompute& cmd, const Option& opt)
    {
        return clip_dispatch(input_blob, output_blob, min, max, "forward", cmd, opt);
    }

    int clip_cuda_inplace(CudaMat& input_blob, float min, float max, CudaCompute& cmd, const Option& opt)
    {
        return clip_dispatch(input_blob, input_blob, min, max, "inplace", cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
