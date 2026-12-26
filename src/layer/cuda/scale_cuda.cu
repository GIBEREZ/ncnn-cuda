// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct ScaleStorage16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    __device__ void operator=(float value)
    {
        bits = bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
    }
};

static int scale_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Scale inplace failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

namespace {

template<typename T, int Width>
struct alignas(Width * sizeof(T)) ScalePack
{
    T v[Width];
};

// Retain the separate FP32 multiply and add of the original Scale path.
template<bool HasBias>
__device__ __forceinline__ float scale_apply(float x, float factor, float offset)
{
    const float product = __fmul_rn(x, factor);
    return HasBias ? __fadd_rn(product, offset) : product;
}

// A 1D input has a different coefficient for every element. Limit vectors
// to four lanes since the model weights (including bias) are FP32.
template<int Width, bool HasBias, typename T, typename S>
__global__ void scale_inplace_elements_kernel(T* data, const S* scale, const float* bias, unsigned int size)
{
    const unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
    if (i >= size)
        return;

    if (i + Width <= size)
    {
        ScalePack<T, Width> x = *reinterpret_cast<const ScalePack<T, Width>*>(data + i);
        const ScalePack<S, Width> factor = *reinterpret_cast<const ScalePack<S, Width>*>(scale + i);
        ScalePack<float, Width> offset = {};
        if (HasBias)
            offset = *reinterpret_cast<const ScalePack<float, Width>*>(bias + i);

        #pragma unroll
        for (int k = 0; k < Width; ++k)
            x.v[k] = scale_apply<HasBias>(x.v[k], factor.v[k], offset.v[k]);

        *reinterpret_cast<ScalePack<T, Width>*>(data + i) = x;
    }
    else
    {
        for (unsigned int j = i; j < size; ++j)
            data[j] = scale_apply<HasBias>(data[j], scale[j], HasBias ? bias[j] : 0.f);
    }
}

// A segment is a row in 2D or one channel in 3D/4D. Index tiles and
// segments independently so no thread needs integer division.
template<int Width, bool HasBias, typename T, typename S>
__global__ void scale_inplace_segments_kernel(T* data, const S* scale, const float* bias,
                                             unsigned int segments, unsigned int size, size_t stride)
{
    const unsigned int i = (blockIdx.x * blockDim.x + threadIdx.x) * Width;
    if (i >= size)
        return;

    for (unsigned int q = blockIdx.y * blockDim.y + threadIdx.y; q < segments; q += gridDim.y * blockDim.y)
    {
        T* ptr = data + q * stride + i;
        const float factor = scale[q];
        const float offset = HasBias ? bias[q] : 0.f;
        if (i + Width <= size)
        {
            ScalePack<T, Width> x = *reinterpret_cast<const ScalePack<T, Width>*>(ptr);
            #pragma unroll
            for (int k = 0; k < Width; ++k)
                x.v[k] = scale_apply<HasBias>(x.v[k], factor, offset);
            *reinterpret_cast<ScalePack<T, Width>*>(ptr) = x;
        }
        else
        {
            for (unsigned int k = 0; k < size - i; ++k)
                ptr[k] = scale_apply<HasBias>(ptr[k], factor, offset);
        }
    }
}

static bool scale_aligned(const CudaMat& blob, size_t alignment)
{
    return blob.refcount || (reinterpret_cast<size_t>(blob.gpu_data) % alignment == 0);
}

template<int Width, bool HasBias, typename T, typename S>
static int scale_launch_segments(T* data, const S* scale, const float* bias, int segments, int size, size_t stride, cudaStream_t stream)
{
    const int vectors = 1 + (size - 1) / Width;
    // Let short rows share a block. The grid-stride loop handles >65535 groups.
    unsigned int lanes = 128;
    while (lanes > 1 && lanes / 2 >= (unsigned int)vectors)
        lanes /= 2;

    const dim3 threads_per_block(lanes, 128 / lanes);
    const unsigned int groups = 1 + (segments - 1) / threads_per_block.y;
    const dim3 blocks_per_grid(1 + (vectors - 1) / lanes, groups < 65535 ? groups : 65535);
    scale_inplace_segments_kernel<Width, HasBias><<<blocks_per_grid, threads_per_block, 0, stream>>>(
        data, scale, bias, segments, size, stride);
    return scale_check_launch();
}

template<bool HasBias, typename T, typename S>
static int scale_launch(CudaMat& input, const CudaMat& scales, const CudaMat& biases, int segments, cudaStream_t stream)
{
    T* data = static_cast<T*>(input.gpu_data);
    const S* scale = static_cast<const S*>(scales.gpu_data);
    const float* bias = HasBias ? static_cast<const float*>(biases.gpu_data) : nullptr;
    if (input.dims == 1 || (input.dims == 2 && input.w == 1))
    {
        const int threads_per_block = 128;
        const bool aligned = scale_aligned(input, 4 * sizeof(T)) && scale_aligned(scales, 4 * sizeof(S))
                             && (!HasBias || scale_aligned(biases, 4 * sizeof(float)));
        const int blocks_per_grid = 1 + (segments - 1) / (threads_per_block * (aligned ? 4 : 1));
        if (aligned)
            scale_inplace_elements_kernel<4, HasBias><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, scale, bias, segments);
        else
            scale_inplace_elements_kernel<1, HasBias><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, scale, bias, segments);
        return scale_check_launch();
    }

    const int size = input.dims == 2 ? input.w : input.w * input.h * input.d;
    const size_t stride = input.dims == 2 ? (size_t)input.w : input.cstep;
    // Owned channels are 16-byte aligned, whereas rows and views can have
    // arbitrary strides. Never let a vector cross a segment boundary.
    const bool aligned_channels = input.dims >= 3 && input.refcount;
    if constexpr (sizeof(T) == 2)
    {
        if (size >= 512 && (aligned_channels || (stride % 8 == 0 && scale_aligned(input, 16))))
            return scale_launch_segments<8, HasBias>(data, scale, bias, segments, size, stride, stream);
    }
    if (size >= 4 && (aligned_channels || (stride % 4 == 0 && scale_aligned(input, 4 * sizeof(T)))))
        return scale_launch_segments<4, HasBias>(data, scale, bias, segments, size, stride, stream);
    return scale_launch_segments<1, HasBias>(data, scale, bias, segments, size, stride, stream);
}

template<typename T>
static int scale_dispatch(CudaMat& input, const CudaMat& scales, const CudaMat& biases, int segments, bool has_bias, cudaStream_t stream)
{
    if (scales.elemsize == sizeof(float))
        return has_bias ? scale_launch<true, T, float>(input, scales, biases, segments, stream)
                        : scale_launch<false, T, float>(input, scales, biases, segments, stream);
    return has_bias ? scale_launch<true, T, T>(input, scales, biases, segments, stream)
                    : scale_launch<false, T, T>(input, scales, biases, segments, stream);
}

} // namespace

int scale_cuda_inplace(CudaMat& input_blob, const CudaMat& scale_data, const CudaMat& bias_data, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA Scale inplace failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    if (input_blob.empty() || input_blob.gpu_data == 0 || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        return -100;
    if (input_blob.dims < 1 || input_blob.dims > 4)
        return -100;
    if (scale_data.empty() || scale_data.gpu_data == 0 || (scale_data.elemsize != sizeof(float) && scale_data.elemsize != input_blob.elemsize))
        return -100;

    int required_scale_count = 0;
    if (input_blob.dims == 1)
        required_scale_count = input_blob.w;
    else if (input_blob.dims == 2)
        required_scale_count = input_blob.h;
    else
        required_scale_count = input_blob.c;

    if (scale_data.total() < required_scale_count)
        return -100;

    const bool has_bias = !bias_data.empty();
    if (has_bias
            && (bias_data.gpu_data == 0 || bias_data.elemsize != sizeof(float) || bias_data.total() < required_scale_count))
    {
        return -100;
    }

    if (input_blob.elemsize == sizeof(float))
        return scale_dispatch<float>(input_blob, scale_data, bias_data, required_scale_count, has_bias, stream);
    if (opt.use_bf16_storage)
        return scale_dispatch<ScaleStorage16<true>>(input_blob, scale_data, bias_data, required_scale_count, has_bias, stream);
    return scale_dispatch<ScaleStorage16<false>>(input_blob, scale_data, bias_data, required_scale_count, has_bias, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
