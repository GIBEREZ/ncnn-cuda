// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dropout_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace ncnn {

    static int dropout_check_launch(const char* path)
    {
        const cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Dropout %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
            return -1;
        }
        return 0;
    }

    template<bool bf16>
    static __device__ __forceinline__ unsigned short dropout_16(unsigned short bits, float scale)
    {
        const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
        const float y = x * scale;
        return bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(y));
    }

    template<bool bf16>
    static __device__ __forceinline__ unsigned int dropout_pair(unsigned int bits, float scale)
    {
        const unsigned int lo = dropout_16<bf16>((unsigned short)bits, scale);
        const unsigned int hi = dropout_16<bf16>((unsigned short)(bits >> 16), scale);
        return lo | (hi << 16);
    }

    // Matching full tensors use their aligned storage, including channel padding.
    template<typename V, bool bf16>
    static __global__ void dropout_kernel(const V* input_blob, V* output_blob, int count, float scale)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const V v = input_blob[i];
        if constexpr (std::is_same<V, float4>::value)
        {
            output_blob[i] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
        }
        else
        {
            output_blob[i] = make_uint4(dropout_pair<bf16>(v.x, scale), dropout_pair<bf16>(v.y, scale),
                                        dropout_pair<bf16>(v.z, scale), dropout_pair<bf16>(v.w, scale));
        }
    }

    // Borrowed buffers may have unrelated offsets, strides or trailing storage.
    template<typename T, bool bf16>
    static __global__ void dropout_view_kernel(const T* input_blob, T* output_blob, int count, int plane,
                                               size_t input_step, size_t output_step, float scale)
    {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;

        const int q = i / plane;
        const int j = i - q * plane;
        const T v = input_blob[q * input_step + j];
        if constexpr (std::is_same<T, float>::value)
            output_blob[q * output_step + j] = v * scale;
        else
            output_blob[q * output_step + j] = dropout_16<bf16>(v, scale);
    }

    template<typename T, bool bf16 = false>
    static int dropout_launch(const CudaMat& input_blob, CudaMat& output_blob, float scale, cudaStream_t stream)
    {
        const int threads_per_block = 128;
        if (input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep)
        {
            using Packet = typename std::conditional<std::is_same<T, float>::value, float4, uint4>::type;
            const int count = input_blob.total() / (sizeof(Packet) / sizeof(T));
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            dropout_kernel<Packet, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const Packet*>(input_blob.gpu_data), static_cast<Packet*>(output_blob.gpu_data), count, scale);
        }
        else
        {
            const int plane = input_blob.w * input_blob.h * input_blob.d;
            const int count = plane * input_blob.c;
            const int blocks_per_grid = (count - 1) / threads_per_block + 1;
            dropout_view_kernel<T, bf16><<<blocks_per_grid, threads_per_block, 0, stream>>>(
                static_cast<const T*>(input_blob.gpu_data), static_cast<T*>(output_blob.gpu_data),
                count, plane, input_blob.cstep, output_blob.cstep, scale);
        }
        return dropout_check_launch(input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
    }

    int dropout_cuda(const CudaMat& input_blob, CudaMat& output_blob, float scale, CudaCompute& cmd, const Option& opt)
    {
        const char* path = input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward";
        cudaStream_t stream = nullptr;
        const int ret = cmd.get_stream(stream);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Dropout %s failed  get_stream returned %d", path, ret);
            return ret;
        }

        if (scale == 1.f)
        {
            if (input_blob.gpu_data == output_blob.gpu_data)
                return 0;

            const size_t bytes = input_blob.elemsize;
            const size_t width = (size_t)input_blob.w * input_blob.h * input_blob.d * bytes;
            const bool whole = input_blob.refcount && output_blob.refcount && input_blob.cstep == output_blob.cstep;
            const cudaError_t err = whole
                ? cudaMemcpyAsync(output_blob.gpu_data, input_blob.gpu_data, input_blob.total() * bytes,
                                  cudaMemcpyDeviceToDevice, stream)
                : cudaMemcpy2DAsync(output_blob.gpu_data, output_blob.cstep * bytes, input_blob.gpu_data,
                                    input_blob.cstep * bytes, width, input_blob.c, cudaMemcpyDeviceToDevice, stream);
            if (err != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Dropout forward failed  identity copy failed  %s", cudaGetErrorString(err));
                return -1;
            }
            return 0;
        }

        if (input_blob.elemsize == 4u)
            return dropout_launch<float>(input_blob, output_blob, scale, stream);
        else if (input_blob.elemsize == 2u && opt.use_bf16_storage)
            return dropout_launch<unsigned short, true>(input_blob, output_blob, scale, stream);
        else if (input_blob.elemsize == 2u && opt.use_fp16_storage)
            return dropout_launch<unsigned short>(input_blob, output_blob, scale, stream);
        NCNN_LOGE("  *  CUDA Dropout %s failed  scaling requires floating-point storage", path);
        return -1;
    }

    int dropout_cuda_inplace(CudaMat& input_blob, float scale, CudaCompute& cmd, const Option& opt)
    {
        return dropout_cuda(input_blob, input_blob, scale, cmd, opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
