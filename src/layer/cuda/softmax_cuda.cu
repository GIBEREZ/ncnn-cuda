// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "softmax_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cuda_runtime.h>

#include <float.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct SoftmaxStorage16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    __device__ void operator=(float value)
    {
        if constexpr (bf16)
        {
            // Rounding a NaN payload can carry into the sign bit and yield zero.
            const unsigned int raw = __float_as_uint(value);
            bits = (raw & 0x7fffffffu) > 0x7f800000u ? (unsigned short)((raw >> 16) | 0x40u)
                                                      : (unsigned short)((raw + 0x8000u) >> 16);
        }
        else
            bits = __half_as_ushort(__float2half_rn(value));
    }
};

static int softmax_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Softmax %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

namespace {

struct SoftmaxParams
{
    int dims;
    int w;
    int h;
    int d;
    int c;
    size_t cstep;
    int axis;
    int axis_size;
    int num_groups;
    size_t stride;
};

__device__ __forceinline__ size_t softmax_group_base(const SoftmaxParams& p, int group)
{
    if (p.dims == 1)
        return 0;

    if (p.dims == 2)
    {
        if (p.axis == 0)
            return group;

        return (size_t)group * p.w;
    }

    if (p.dims == 3)
    {
        if (p.axis == 0)
            return group;

        if (p.axis == 1)
        {
            const int q = group / p.w;
            const int x = group - q * p.w;
            return (size_t)q * p.cstep + x;
        }

        const int q = group / p.h;
        const int y = group - q * p.h;
        return (size_t)q * p.cstep + (size_t)y * p.w;
    }

    if (p.axis == 0)
        return group;

    if (p.axis == 1)
    {
        const int plane = p.w * p.h;
        const int q = group / plane;
        const int spatial = group - q * plane;
        return (size_t)q * p.cstep + spatial;
    }

    if (p.axis == 2)
    {
        const int plane = p.d * p.w;
        const int q = group / plane;
        const int rem = group - q * plane;
        const int z = rem / p.w;
        const int x = rem - z * p.w;
        return (size_t)q * p.cstep + (size_t)z * p.h * p.w + x;
    }

    const int plane = p.d * p.h;
    const int q = group / plane;
    const int rem = group - q * plane;
    const int z = rem / p.h;
    const int y = rem - z * p.h;
    return (size_t)q * p.cstep + (size_t)z * p.h * p.w + (size_t)y * p.w;
}

__device__ __forceinline__ float warp_reduce_max(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        const float other = __shfl_down_sync(0xffffffff, value, offset);
        if (other > value)
            value = other;
    }

    return __shfl_sync(0xffffffff, value, 0);
}

__device__ __forceinline__ float warp_reduce_sum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return __shfl_sync(0xffffffff, value, 0);
}

template<int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_max(float value, float* shared)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    value = warp_reduce_max(value);
    if (lane == 0)
        shared[warp] = value;
    __syncthreads();

    if (warp == 0)
    {
        value = lane < BLOCK_SIZE / 32 ? shared[lane] : -FLT_MAX;
        value = warp_reduce_max(value);
        if (lane == 0)
            shared[0] = value;
    }
    __syncthreads();

    const float result = shared[0];
    __syncthreads();
    return result;
}

template<int BLOCK_SIZE>
__device__ __forceinline__ float block_reduce_sum(float value, float* shared)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    value = warp_reduce_sum(value);
    if (lane == 0)
        shared[warp] = value;
    __syncthreads();

    if (warp == 0)
    {
        value = lane < BLOCK_SIZE / 32 ? shared[lane] : 0.f;
        value = warp_reduce_sum(value);
        if (lane == 0)
            shared[0] = value;
    }
    __syncthreads();

    const float result = shared[0];
    __syncthreads();
    return result;
}

// Only FP32 can use the output buffer as exponent scratch. Recompute
// for narrow storage so normalization precedes the single rounding.
template<typename T>
__global__ void softmax_thread_kernel(const T* input, T* output, SoftmaxParams p)
{
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= p.num_groups)
        return;

    const size_t base = softmax_group_base(p, group);

    float max_value = -FLT_MAX;
    for (int i = 0; i < p.axis_size; i++)
    {
        const float value = input[base + (size_t)i * p.stride];
        if (value > max_value)
            max_value = value;
    }

    float sum = 0.f;
    for (int i = 0; i < p.axis_size; i++)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = __expf(input[index] - max_value);
        if (sizeof(T) == sizeof(float))
            output[index] = value;
        sum += value;
    }

    const float inv_sum = 1.f / sum;
    for (int i = 0; i < p.axis_size; i++)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = sizeof(T) == sizeof(float) ? (float)output[index] : __expf(input[index] - max_value);
        output[index] = value * inv_sum;
    }
}

// Cache a complete reduction in FP32, including the exponentials. For
// strided axes, interleave eight independent columns within each warp.
template<int LANES, int ITEMS, typename T>
__global__ __launch_bounds__(LANES < 128 ? 128 : LANES) void softmax_row_kernel(const T* input, T* output, SoftmaxParams p, int rows_per_channel, size_t channel_padding)
{
    const int width = p.axis_size;
    int lane = threadIdx.x & (LANES - 1);
    int row = blockIdx.x * (blockDim.x / LANES);
    if constexpr (LANES < 32)
    {
        const int columns = 32 / LANES;
        lane = (threadIdx.x & 31) / columns;
        row += (threadIdx.x / 32) * columns + threadIdx.x % columns;
    }
    else
        row += threadIdx.x / LANES;
    [[maybe_unused]] unsigned mask = 0xffffffff;
    if constexpr (LANES < 32)
        mask = __ballot_sync(mask, row < p.num_groups);
    if (row >= p.num_groups)
        return;

    size_t base = (size_t)row * width;
    if constexpr (LANES < 32)
        base = softmax_group_base(p, row);
    else if (channel_padding)
        base += (row / rows_per_channel) * channel_padding;
    const size_t stride = LANES < 32 ? p.stride : 1;

    [[maybe_unused]] __shared__ float shared[LANES > 32 ? LANES / 32 : 1];
    float values[ITEMS];
    float max_value = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < ITEMS; i++)
    {
        const int x = lane + i * LANES;
        const float value = x < width ? (float)input[base + x * stride] : -FLT_MAX;
        values[i] = value;
        if (value > max_value)
            max_value = value;
    }
    if constexpr (LANES < 32)
    {
        for (int offset = 16; offset >= 32 / LANES; offset /= 2)
            max_value = fmaxf(max_value, __shfl_xor_sync(mask, max_value, offset));
    }
    else if constexpr (LANES == 32)
        max_value = warp_reduce_max(max_value);
    else
        max_value = block_reduce_max<LANES>(max_value, shared);

    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < ITEMS; i++)
    {
        // Exclude tail lanes even when a valid row contains only -FLT_MAX.
        values[i] = lane + i * LANES < width ? __expf(values[i] - max_value) : 0.f;
        sum += values[i];
    }
    if constexpr (LANES < 32)
    {
        for (int offset = 16; offset >= 32 / LANES; offset /= 2)
            sum += __shfl_xor_sync(mask, sum, offset);
    }
    else if constexpr (LANES == 32)
        sum = warp_reduce_sum(sum);
    else
        sum = block_reduce_sum<LANES>(sum, shared);
    const float inv_sum = 1.f / sum;

    #pragma unroll
    for (int i = 0; i < ITEMS; i++)
    {
        const int x = lane + i * LANES;
        if (x < width)
            output[base + x * stride] = values[i] * inv_sum;
    }
}

template<int WARPS_PER_BLOCK, typename T>
__global__ __launch_bounds__(WARPS_PER_BLOCK * 32) void softmax_warp_kernel(const T* input, T* output, SoftmaxParams p)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int group = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (group >= p.num_groups)
        return;

    const size_t base = softmax_group_base(p, group);

    float max_value = -FLT_MAX;
    for (int i = lane; i < p.axis_size; i += 32)
    {
        const float value = input[base + (size_t)i * p.stride];
        if (value > max_value)
            max_value = value;
    }
    max_value = warp_reduce_max(max_value);

    float sum = 0.f;
    for (int i = lane; i < p.axis_size; i += 32)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = __expf(input[index] - max_value);
        if (sizeof(T) == sizeof(float))
            output[index] = value;
        sum += value;
    }
    const float inv_sum = 1.f / warp_reduce_sum(sum);

    for (int i = lane; i < p.axis_size; i += 32)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = sizeof(T) == sizeof(float) ? (float)output[index] : __expf(input[index] - max_value);
        output[index] = value * inv_sum;
    }
}

template<int BLOCK_SIZE, typename T>
__global__ __launch_bounds__(BLOCK_SIZE) void softmax_block_kernel(const T* input, T* output, SoftmaxParams p)
{
    __shared__ float shared[BLOCK_SIZE / 32];

    const int group = blockIdx.x;
    const size_t base = softmax_group_base(p, group);

    float max_value = -FLT_MAX;
    for (int i = threadIdx.x; i < p.axis_size; i += BLOCK_SIZE)
    {
        const float value = input[base + (size_t)i * p.stride];
        if (value > max_value)
            max_value = value;
    }
    max_value = block_reduce_max<BLOCK_SIZE>(max_value, shared);

    float sum = 0.f;
    for (int i = threadIdx.x; i < p.axis_size; i += BLOCK_SIZE)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = __expf(input[index] - max_value);
        if (sizeof(T) == sizeof(float))
            output[index] = value;
        sum += value;
    }
    const float inv_sum = 1.f / block_reduce_sum<BLOCK_SIZE>(sum, shared);

    for (int i = threadIdx.x; i < p.axis_size; i += BLOCK_SIZE)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = sizeof(T) == sizeof(float) ? (float)output[index] : __expf(input[index] - max_value);
        output[index] = value * inv_sum;
    }
}

static int softmax_shape(const CudaMat& blob, int& axis, SoftmaxParams& p)
{
    const int dims = blob.dims;
    if (dims < 1 || dims > 4)
        return -1;

    if (blob.gpu_data == 0)
        return -1;

    if (axis < 0)
        axis += dims;
    if (axis < 0 || axis >= dims)
        return -1;

    p.dims = dims;
    p.w = blob.w;
    p.h = blob.h;
    p.d = blob.d;
    p.c = blob.c;
    p.cstep = blob.cstep;
    p.axis = axis;

    if (dims == 1)
    {
        p.axis_size = blob.w;
        p.num_groups = 1;
        p.stride = 1;
    }
    else if (dims == 2)
    {
        if (axis == 0)
        {
            p.axis_size = blob.h;
            p.num_groups = blob.w;
            p.stride = blob.w;
        }
        else
        {
            p.axis_size = blob.w;
            p.num_groups = blob.h;
            p.stride = 1;
        }
    }
    else if (dims == 3)
    {
        if (axis == 0)
        {
            p.axis_size = blob.c;
            p.num_groups = blob.w * blob.h;
            p.stride = blob.cstep;
        }
        else if (axis == 1)
        {
            p.axis_size = blob.h;
            p.num_groups = blob.c * blob.w;
            p.stride = blob.w;
        }
        else
        {
            p.axis_size = blob.w;
            p.num_groups = blob.c * blob.h;
            p.stride = 1;
        }
    }
    else
    {
        if (axis == 0)
        {
            p.axis_size = blob.c;
            p.num_groups = blob.w * blob.h * blob.d;
            p.stride = blob.cstep;
        }
        else if (axis == 1)
        {
            p.axis_size = blob.d;
            p.num_groups = blob.c * blob.w * blob.h;
            p.stride = (size_t)blob.w * blob.h;
        }
        else if (axis == 2)
        {
            p.axis_size = blob.h;
            p.num_groups = blob.c * blob.d * blob.w;
            p.stride = blob.w;
        }
        else
        {
            p.axis_size = blob.w;
            p.num_groups = blob.c * blob.d * blob.h;
            p.stride = 1;
        }
    }

    return p.axis_size > 0 && p.num_groups > 0 && p.stride > 0 ? 0 : -1;
}

template<typename T>
static int launch_softmax(const T* input, T* output, const SoftmaxParams& p, cudaStream_t stream)
{
    if (p.stride == 1 && (p.axis_size == 56 || (p.axis_size > 128 && p.axis_size <= 4096)))
    {
        const int rows_per_channel = p.axis == 0 ? p.num_groups : p.num_groups / p.c;
        const size_t channel_padding = p.c > 1 && p.axis != 0 ? p.cstep - (size_t)rows_per_channel * p.axis_size : 0;

        if (p.axis_size <= 256)
        {
            const int threads_per_block = 128;
            const int blocks_per_grid = (p.num_groups - 1) / (threads_per_block / 32) + 1;
            if (p.axis_size == 56)
                softmax_row_kernel<32, 2><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
            else
                softmax_row_kernel<32, 8><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
        }
        else if (p.axis_size <= 1024)
            softmax_row_kernel<256, 4><<<p.num_groups, 256, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
        else
            softmax_row_kernel<512, 8><<<p.num_groups, 512, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
    }
    else if (p.stride != 1 && p.num_groups >= 128 && p.axis_size > 16 && p.axis_size <= 64)
    {
        const int threads_per_block = 128;
        const int blocks_per_grid = (p.num_groups - 1) / (threads_per_block / 4) + 1;
        softmax_row_kernel<4, 16><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, 0, 0);
    }
    else if (p.stride != 1 && p.num_groups >= 128)
    {
        const int threads_per_block = 256;
        const int blocks_per_grid = (p.num_groups + threads_per_block - 1) / threads_per_block;
        softmax_thread_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p);
    }
    else if (p.axis_size <= 128)
    {
        const int warps_per_block = 8;
        const int blocks_per_grid = (p.num_groups + warps_per_block - 1) / warps_per_block;
        softmax_warp_kernel<8><<<blocks_per_grid, warps_per_block * 32, 0, stream>>>(input, output, p);
    }
    else if (p.axis_size <= 1024)
    {
        softmax_block_kernel<256><<<p.num_groups, 256, 0, stream>>>(input, output, p);
    }
    else
    {
        softmax_block_kernel<1024><<<p.num_groups, 1024, 0, stream>>>(input, output, p);
    }

    return softmax_check_launch(input == output ? "inplace" : "forward");
}

} // namespace

int softmax_cuda(const CudaMat& input_blob, CudaMat& output_blob, int axis, CudaCompute& cmd, const Option& opt)
{
    SoftmaxParams p;
    if (softmax_shape(input_blob, axis, p) != 0 || output_blob.empty() || !output_blob.gpu_data
        || output_blob.elemsize != input_blob.elemsize || (input_blob.c > 1 && output_blob.cstep != input_blob.cstep))
    {
        NCNN_LOGE("  *  CUDA Softmax %s failed  invalid axis or output layout", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
        return -1;
    }

    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Softmax %s failed  get_stream returned %d", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", ret);
        return ret;
    }

    using FP16 = SoftmaxStorage16<false>;
    using BF16 = SoftmaxStorage16<true>;
    if (input_blob.elemsize == 4u)
        return launch_softmax(static_cast<const float*>(input_blob.gpu_data), static_cast<float*>(output_blob.gpu_data), p, stream);
    if (input_blob.elemsize == 2u && opt.use_bf16_storage)
        return launch_softmax(static_cast<const BF16*>(input_blob.gpu_data), static_cast<BF16*>(output_blob.gpu_data), p, stream);
    if (input_blob.elemsize == 2u && opt.use_fp16_storage && !opt.use_bf16_storage)
        return launch_softmax(static_cast<const FP16*>(input_blob.gpu_data), static_cast<FP16*>(output_blob.gpu_data), p, stream);
    NCNN_LOGE("  *  CUDA Softmax %s failed  unsupported storage options", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
    return -1;
}

int softmax_cuda_inplace(CudaMat& input_blob, int axis, CudaCompute& cmd, const Option& opt)
{
    return softmax_cuda(input_blob, input_blob, axis, cmd, opt);
}

} // namespace ncnn

#endif // NCNN_CUDA
