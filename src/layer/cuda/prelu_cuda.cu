// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "prelu_cuda.h"

#if NCNN_CUDA

#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

static int prelu_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA PReLU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

__device__ __forceinline__ float prelu_cuda_apply(float value, float slope)
{
    return value < 0.f ? value * slope : value;
}

// Both 16-bit formats use the original FP32 slopes and FP32 products.
template<bool bf16>
struct PReLUStorage16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    __device__ void operator=(float x)
    {
        bits = bf16 ? (unsigned short)((__float_as_uint(x) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(x));
    }
};

template<typename T>
struct alignas(16) PReLUVector
{
    T value[16 / sizeof(T)];
};

// One segment is a row, a channel, or the entire dense tensor. Several short
// segments share a block. Neither the data address nor the slope needs division.
template<typename T, bool per_element, bool vectorized>
static __global__ void prelu_kernel(const T* input, T* output, const float* slopes, float slope_value,
                                    unsigned int width, unsigned int segments, size_t input_stride, size_t output_stride)
{
    constexpr int lanes = vectorized ? 16 / sizeof(T) : 1;
    const unsigned int x = (blockIdx.x * blockDim.x + threadIdx.x) * lanes;
    if (x >= width)
        return;

    // grid.y is limited to 65535. Keep the segment stride for very tall tensors.
    const unsigned int first = blockIdx.y * blockDim.y + threadIdx.y;
    for (unsigned int q = first; q < segments; q += gridDim.y * blockDim.y)
    {
        const T* src = input + q * input_stride + x;
        T* dst = output + q * output_stride + x;
        const float slope = !per_element && slopes ? slopes[q] : slope_value;
        if (vectorized && x + lanes <= width)
        {
            const PReLUVector<T> v = *reinterpret_cast<const PReLUVector<T>*>(src);
            PReLUVector<T> result;
            if (per_element)
            {
                // 1D slopes remain FP32 even when the activations are 16-bit.
                #pragma unroll
                for (int i = 0; i < lanes; i += 4)
                {
                    const PReLUVector<float> s = *reinterpret_cast<const PReLUVector<float>*>(slopes + x + i);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        result.value[i + j] = prelu_cuda_apply(v.value[i + j], s.value[j]);
                }
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < lanes; ++i)
                    result.value[i] = prelu_cuda_apply(v.value[i], slope);
            }
            *reinterpret_cast<PReLUVector<T>*>(dst) = result;
        }
        else
        {
            // Scalar views and the last partial vector must leave every gap intact.
            #pragma unroll
            for (int i = 0; i < lanes; ++i)
                if (x + i < width)
                    dst[i] = prelu_cuda_apply(src[i], per_element ? slopes[x + i] : slope);
        }
    }
}

static bool prelu_vector_aligned(const CudaMat& m)
{
    return m.refcount || (reinterpret_cast<size_t>(m.gpu_data) & 15) == 0;
}

template<typename T>
static int prelu_launch(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& slope_data, const float* slopes, float slope_value, cudaStream_t stream)
{
    const T* input = static_cast<const T*>(input_blob.gpu_data);
    T* output = static_cast<T*>(output_blob.gpu_data);
    const bool per_element = slopes && input_blob.dims == 1;
    const bool per_row = slopes && input_blob.dims == 2;
    unsigned int width = per_row ? input_blob.w : input_blob.w * input_blob.h * input_blob.d;
    unsigned int segments = per_row ? input_blob.h : input_blob.c;
    const size_t input_stride = per_row ? width : input_blob.cstep;
    const size_t output_stride = per_row ? width : output_blob.cstep;
    if (!slopes && input_stride == width && output_stride == width)
    {
        width *= segments;
        segments = 1;
    }

    constexpr unsigned int lanes = 16 / sizeof(T);
    const bool stride_aligned = segments == 1 || (!per_row && input_blob.refcount && output_blob.refcount)
                                || (input_stride % lanes == 0 && output_stride % lanes == 0);
    const bool vectorized = width >= lanes && stride_aligned && prelu_vector_aligned(input_blob)
                            && prelu_vector_aligned(output_blob) && (!per_element || prelu_vector_aligned(slope_data));

    const unsigned int work = vectorized ? (width + lanes - 1) / lanes : width;
    unsigned int tx = 128;
    while (tx > 1 && work <= tx / 2)
        tx /= 2;
    // Compact scalar rows have no gap. Let a warp span row boundaries instead
    // of leaving its upper lanes idle, and group short segments into one CTA.
    if (per_row && !vectorized && work <= 64)
        tx = work;
    const unsigned int ty = (std::min)(segments, 128 / tx);
    const dim3 threads_per_block(tx, ty);
    const dim3 blocks_per_grid((work + tx - 1) / tx, (std::min)(65535u, (segments + ty - 1) / ty));

    if (vectorized)
    {
        if (per_element)
            prelu_kernel<T, true, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, slopes, slope_value, width, segments, input_stride, output_stride);
        else
            prelu_kernel<T, false, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, slopes, slope_value, width, segments, input_stride, output_stride);
    }
    else if (per_element)
        prelu_kernel<T, true, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, slopes, slope_value, width, segments, input_stride, output_stride);
    else
        prelu_kernel<T, false, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, slopes, slope_value, width, segments, input_stride, output_stride);

    return prelu_check_launch(input == output ? "inplace" : "forward");
}

static bool prelu_cuda_output_shape_matches(const CudaMat& input_blob, const CudaMat& output_blob)
{
    if (output_blob.dims != input_blob.dims
            || output_blob.w != input_blob.w
            || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d
            || output_blob.c != input_blob.c
            || output_blob.elemsize != input_blob.elemsize)
        return false;

    if (input_blob.dims == 1)
        return input_blob.cstep >= (size_t)input_blob.w && output_blob.cstep >= (size_t)output_blob.w;
    if (input_blob.dims == 2)
        return input_blob.cstep >= (size_t)input_blob.w * input_blob.h
               && output_blob.cstep >= (size_t)output_blob.w * output_blob.h;
    if (input_blob.dims == 3 || input_blob.dims == 4)
    {
        const size_t channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
        return input_blob.cstep >= channel_size && output_blob.cstep >= channel_size;
    }

    return false;
}

int prelu_cuda(const CudaMat& input_blob, CudaMat& output_blob, const CudaMat& slope_data, int num_slope, float slope_value, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA PReLU %s failed  get_stream returned %d", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", stream_ret);
        return stream_ret;
    }

    if (input_blob.empty() || input_blob.gpu_data == 0)
        return -100;
    if (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        return -100;

    if (output_blob.empty() || output_blob.gpu_data == 0)
        return -100;
    if (!prelu_cuda_output_shape_matches(input_blob, output_blob))
        return -100;

    const float* slope_ptr = 0;
    if (num_slope > 1)
    {
        int required_slope_count = 0;
        if (input_blob.dims == 1)
            required_slope_count = input_blob.w;
        else if (input_blob.dims == 2)
            required_slope_count = input_blob.h;
        else
            required_slope_count = input_blob.c;

        if (slope_data.empty() || slope_data.gpu_data == 0 || slope_data.elemsize != sizeof(float)
            || num_slope < required_slope_count || slope_data.total() < required_slope_count)
            return -100;
        slope_ptr = static_cast<const float*>(slope_data.gpu_data);
    }

    if (input_blob.elemsize == sizeof(float))
        return prelu_launch<float>(input_blob, output_blob, slope_data, slope_ptr, slope_value, stream);
    if (opt.use_bf16_storage)
        return prelu_launch<PReLUStorage16<true> >(input_blob, output_blob, slope_data, slope_ptr, slope_value, stream);
    return prelu_launch<PReLUStorage16<false> >(input_blob, output_blob, slope_data, slope_ptr, slope_value, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
