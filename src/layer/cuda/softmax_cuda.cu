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

template<bool BROADCAST = true>
__device__ __forceinline__ float warp_reduce_max(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
    {
        const float other = __shfl_down_sync(0xffffffff, value, offset);
        if (other > value)
            value = other;
    }

    return BROADCAST ? __shfl_sync(0xffffffff, value, 0) : value;
}

template<bool BROADCAST = true>
__device__ __forceinline__ float warp_reduce_sum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return BROADCAST ? __shfl_sync(0xffffffff, value, 0) : value;
}

template<int BLOCK_SIZE, bool MAXIMUM>
__device__ __forceinline__ float softmax_block_reduce(float value)
{
    // Each specialization owns its scratch. Every warp finishes the same
    // short reduction, so no shared broadcast or reuse barrier is needed.
    constexpr int warps = BLOCK_SIZE / 32;
    __shared__ float partials[warps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    value = MAXIMUM ? warp_reduce_max<false>(value) : warp_reduce_sum<false>(value);
    if (lane == 0)
        partials[warp] = value;
    __syncthreads();

    value = lane < warps ? partials[lane] : (MAXIMUM ? -FLT_MAX : 0.f);
    #pragma unroll
    for (int offset = warps / 2; offset > 0; offset >>= 1)
    {
        const float other = __shfl_down_sync(0xffffffff, value, offset);
        if constexpr (MAXIMUM)
            value = other > value ? other : value;
        else
            value += other;
    }
    return __shfl_sync(0xffffffff, value, 0);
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
// Dispatch guarantees FULL_ITEMS complete rounds before the possible tail.
template<int LANES, int ITEMS, int FULL_ITEMS = ITEMS / 2, typename T>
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
    const int row_count = LANES == 4 && rows_per_channel ? rows_per_channel : p.num_groups;
    [[maybe_unused]] unsigned mask = 0xffffffff;
    if constexpr (LANES == 4)
        mask = __ballot_sync(mask, row < row_count);
    if (row >= row_count)
        return;

    size_t base = (size_t)row * width;
    if constexpr (LANES < 32 && ITEMS > 1)
    {
        if (LANES == 4 && rows_per_channel)
            base = (size_t)blockIdx.y * p.cstep + (size_t)blockIdx.z * width * p.stride + row;
        else
            base = softmax_group_base(p, row);
    }
    else if (channel_padding)
        base += (rows_per_channel == 1 ? row : row / rows_per_channel) * channel_padding;
    const size_t stride = LANES < 32 ? p.stride : 1;

    float values[ITEMS];
    float max_value = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < ITEMS; i++)
    {
        const int x = lane + i * LANES;
        const float value = (i < FULL_ITEMS || x < width) ? (float)input[base + x * stride] : -FLT_MAX;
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
        max_value = softmax_block_reduce<LANES, true>(max_value);

    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < ITEMS; i++)
    {
        // Exclude tail lanes even when a valid row contains only -FLT_MAX.
        values[i] = (i < FULL_ITEMS || lane + i * LANES < width) ? __expf(values[i] - max_value) : 0.f;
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
        sum = softmax_block_reduce<LANES, false>(sum);
    const float inv_sum = 1.f / sum;

    #pragma unroll
    for (int i = 0; i < ITEMS; i++)
    {
        const int x = lane + i * LANES;
        if (i < FULL_ITEMS || x < width)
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
    const int group = blockIdx.x;
    const size_t base = softmax_group_base(p, group);

    float max_value = -FLT_MAX;
    for (int i = threadIdx.x; i < p.axis_size; i += BLOCK_SIZE)
    {
        const float value = input[base + (size_t)i * p.stride];
        if (value > max_value)
            max_value = value;
    }
    max_value = softmax_block_reduce<BLOCK_SIZE, true>(max_value);

    float sum = 0.f;
    for (int i = threadIdx.x; i < p.axis_size; i += BLOCK_SIZE)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = __expf(input[index] - max_value);
        if (sizeof(T) == sizeof(float))
            output[index] = value;
        sum += value;
    }
    const float inv_sum = 1.f / softmax_block_reduce<BLOCK_SIZE, false>(sum);

    for (int i = threadIdx.x; i < p.axis_size; i += BLOCK_SIZE)
    {
        const size_t index = base + (size_t)i * p.stride;
        const float value = sizeof(T) == sizeof(float) ? (float)output[index] : __expf(input[index] - max_value);
        output[index] = value * inv_sum;
    }
}

// A tile fits in registers. Its statistics stay in FP32 until the final store.
constexpr int softmax_tile_threads = 256;
constexpr int softmax_tile_items = 4;
constexpr int softmax_tile_size = softmax_tile_threads * softmax_tile_items;

template<typename T>
__global__ void softmax_tile_kernel(const T* input, float* stats, SoftmaxParams p)
{
    const size_t base = softmax_group_base(p, blockIdx.y);
    const int first = blockIdx.x * softmax_tile_size + threadIdx.x;
    float values[softmax_tile_items];
    float maximum = -FLT_MAX;
    #pragma unroll
    for (int i = 0; i < softmax_tile_items; ++i)
    {
        const int x = first + i * softmax_tile_threads;
        values[i] = x < p.axis_size ? (float)input[base + x] : -FLT_MAX;
        maximum = values[i] > maximum ? values[i] : maximum;
    }
    maximum = softmax_block_reduce<softmax_tile_threads, true>(maximum);

    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < softmax_tile_items; ++i)
    {
        if (first + i * softmax_tile_threads < p.axis_size)
            sum += __expf(values[i] - maximum);
    }
    sum = softmax_block_reduce<softmax_tile_threads, false>(sum);
    if (threadIdx.x == 0)
    {
        // Separate FP32 arrays per row require only scalar workspace alignment.
        const unsigned int index = 2 * blockIdx.y * gridDim.x + blockIdx.x;
        stats[index] = maximum;
        stats[index + gridDim.x] = sum;
    }
}

template<typename T>
__global__ void softmax_tile_apply_kernel(const T* input, T* output, const float* stats, SoftmaxParams p)
{
    // Every block merges the row's tile statistics, one pair per thread.
    // All input reads and writes in this pass stay inside the owned tile.
    const unsigned int index = 2 * blockIdx.y * gridDim.x + threadIdx.x;
    const float local_max = threadIdx.x < gridDim.x ? stats[index] : -FLT_MAX;
    const float local_sum = threadIdx.x < gridDim.x ? stats[index + gridDim.x] : 0.f;
    const float maximum = softmax_block_reduce<softmax_tile_threads, true>(local_max);
    const float partial = local_sum * __expf(local_max - maximum);
    const float inv_sum = 1.f / softmax_block_reduce<softmax_tile_threads, false>(partial);

    const size_t base = softmax_group_base(p, blockIdx.y);
    const int first = blockIdx.x * softmax_tile_size + threadIdx.x;
    #pragma unroll
    for (int i = 0; i < softmax_tile_items; ++i)
    {
        const int x = first + i * softmax_tile_threads;
        if (x < p.axis_size)
            output[base + x] = __expf(input[base + x] - maximum) * inv_sum;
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
static int launch_softmax(const T* input, T* output, const SoftmaxParams& p, cudaStream_t stream, const Option& opt)
{
    if (p.stride == 1 && p.num_groups <= 32 && p.axis_size >= 16 * softmax_tile_size
        && p.axis_size <= softmax_tile_threads * softmax_tile_size && opt.workspace_cudaallocator)
    {
        const char* path = input == output ? "inplace" : "forward";
        const int tiles = (p.axis_size - 1) / softmax_tile_size + 1;
        CudaMat workspace;
        workspace.create(2 * p.num_groups * tiles, sizeof(float), opt.workspace_cudaallocator);
        if (workspace.empty())
        {
            NCNN_LOGE("  *  CUDA Softmax %s failed  tile statistics allocation failed", path);
            return -100;
        }
        float* stats = static_cast<float*>(workspace.gpu_data);
        const dim3 blocks_per_grid(tiles, p.num_groups);
        softmax_tile_kernel<<<blocks_per_grid, softmax_tile_threads, 0, stream>>>(input, stats, p);
        const int ret = softmax_check_launch(path);
        if (ret != 0)
            return ret;
        softmax_tile_apply_kernel<<<blocks_per_grid, softmax_tile_threads, 0, stream>>>(input, output, stats, p);
        return softmax_check_launch(path);
    }

    // A singleton axis visits each logical element once in channel order.
    if (p.axis_size == 1 || (p.stride == 1 && p.axis_size <= 4096))
    {
        const int rows_per_channel = p.axis == 0 ? p.num_groups : p.num_groups / p.c;
        const size_t channel_padding = p.c > 1 && p.axis != 0 ? p.cstep - (size_t)rows_per_channel * p.axis_size : 0;

        if (p.axis_size == 1)
        {
            const int threads_per_block = 128;
            const int blocks_per_grid = (p.num_groups - 1) / threads_per_block + 1;
            softmax_row_kernel<1, 1, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
        }
        else if (p.axis_size <= 256)
        {
            const int threads_per_block = 128;
            const int blocks_per_grid = (p.num_groups - 1) / (threads_per_block / 32) + 1;
            if (p.axis_size <= 32)
                softmax_row_kernel<32, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
            else if (p.axis_size <= 64)
                softmax_row_kernel<32, 2><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
            else if (p.axis_size <= 128)
                softmax_row_kernel<32, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
            else
                softmax_row_kernel<32, 8><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
        }
        else if (p.axis_size <= 1024)
            softmax_row_kernel<256, 4, 1><<<p.num_groups, 256, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
        else if (p.axis_size <= 2048)
            softmax_row_kernel<512, 4><<<p.num_groups, 512, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
        else
            softmax_row_kernel<512, 8><<<p.num_groups, 512, 0, stream>>>(input, output, p, rows_per_channel, channel_padding);
    }
    else if (p.stride != 1 && p.num_groups >= 128 && p.axis_size <= 16)
    {
        const int threads_per_block = 128;
        const int blocks_per_grid = (p.num_groups - 1) / threads_per_block + 1;
        if (p.axis_size <= 4)
            softmax_row_kernel<1, 4><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, 0, 0);
        else if (p.axis_size <= 8)
            softmax_row_kernel<1, 8><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, 0, 0);
        else
            softmax_row_kernel<1, 16><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, 0, 0);
    }
    else if (p.stride != 1 && p.num_groups >= 128 && p.axis_size <= 64)
    {
        const int threads_per_block = 128;
        const int columns_per_block = threads_per_block / 4;
        // Map independent planes to grid coordinates to avoid per-thread
        // division. Keep flat grouping for narrow planes and large grids.
        const int depth = p.dims == 4 && p.axis == 2 ? p.d : 1;
        const bool split = p.axis != 0 && p.stride >= columns_per_block && p.c <= 65535 && depth <= 65535;
        const int columns = split ? (int)p.stride : p.num_groups;
        const dim3 blocks_per_grid((columns - 1) / columns_per_block + 1, split ? p.c : 1, split ? depth : 1);
        if (p.axis_size <= 32)
            softmax_row_kernel<4, 8><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, split ? columns : 0, 0);
        else
            softmax_row_kernel<4, 16><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, output, p, split ? columns : 0, 0);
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
        || output_blob.elemsize != input_blob.elemsize)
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

    // Strided views can have a different pitch from a freshly allocated
    // output. Compact only the valid rows, then normalize the output in place.
    const void* input = input_blob.gpu_data;
    if (input_blob.c > 1 && input_blob.cstep != output_blob.cstep)
    {
        const size_t plane = (size_t)input_blob.w * input_blob.h * input_blob.d;
        const size_t elemsize = input_blob.elemsize;
        if (input_blob.cstep < plane || output_blob.cstep < plane || input == output_blob.gpu_data
            || softmax_shape(output_blob, axis, p) != 0)
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  incompatible channel pitches");
            return -1;
        }

        const cudaError_t err = cudaMemcpy2DAsync(output_blob.gpu_data, output_blob.cstep * elemsize,
                                                  input, input_blob.cstep * elemsize, plane * elemsize, input_blob.c,
                                                  cudaMemcpyDeviceToDevice, stream);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  channel copy failed  %s", cudaGetErrorString(err));
            return -1;
        }
        input = output_blob.gpu_data;
    }

    using FP16 = SoftmaxStorage16<false>;
    using BF16 = SoftmaxStorage16<true>;
    if (input_blob.elemsize == 4u)
        return launch_softmax(static_cast<const float*>(input), static_cast<float*>(output_blob.gpu_data), p, stream, opt);
    if (input_blob.elemsize == 2u && opt.use_bf16_storage)
        return launch_softmax(static_cast<const BF16*>(input), static_cast<BF16*>(output_blob.gpu_data), p, stream, opt);
    if (input_blob.elemsize == 2u && opt.use_fp16_storage && !opt.use_bf16_storage)
        return launch_softmax(static_cast<const FP16*>(input), static_cast<FP16*>(output_blob.gpu_data), p, stream, opt);
    NCNN_LOGE("  *  CUDA Softmax %s failed  unsupported storage options", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
    return -1;
}

int softmax_cuda_inplace(CudaMat& input_blob, int axis, CudaCompute& cmd, const Option& opt)
{
    return softmax_cuda(input_blob, input_blob, axis, cmd, opt);
}

} // namespace ncnn

#endif // NCNN_CUDA
