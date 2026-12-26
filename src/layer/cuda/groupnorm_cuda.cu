// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "groupnorm_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

// Match float32_to_bfloat16(), including ties away from zero.
struct GroupNormBFloat16
{
    unsigned short bits;

    __device__ operator float() const
    {
        return __uint_as_float((unsigned int)bits << 16);
    }

    __device__ void operator=(float value)
    {
        bits = (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
    }
};

template<typename T>
static __device__ T groupnorm_warp_sum(T value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return value;
}

template<int block_size, typename T>
static __device__ T groupnorm_block_sum(T value, T* warp_sums)
{
    value = groupnorm_warp_sum(value);
    if (block_size == 32)
        return __shfl_sync(0xffffffff, value, 0);

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0)
        warp_sums[warp] = value;
    __syncthreads();

    if (warp == 0)
    {
        value = lane < block_size / 32 ? warp_sums[lane] : 0.f;
        value = groupnorm_warp_sum(value);
        if (lane == 0)
            warp_sums[0] = value;
    }
    __syncthreads();

    return warp_sums[0];
}

template<int block_size>
__global__ void groupnorm_kernel(const float* input, float* output, size_t cstep, int size, int channels_g, float eps,
                                 const float* gamma, const float* beta)
{
    __shared__ double mean_sums[block_size / 32];
    __shared__ double variance_sums[block_size / 32];

    const int group = blockIdx.x;
    const int channel_begin = group * channels_g;
    const int tid = threadIdx.x;
    const int group_area = size * channels_g;
    const float* group_input = input + channel_begin * cstep;
    float* group_output = output + channel_begin * cstep;

    float anchor = group_input[0];
    double sum = 0.0;
    for (int q = 0; q < channels_g; q++)
    {
        const float* ptr = group_input + q * cstep;
        for (int i = tid; i < size; i += block_size)
            sum += ptr[i] - anchor;
    }
    const double mean = anchor + groupnorm_block_sum<block_size>(sum, mean_sums) / group_area;

    double sqsum = 0.0;
    for (int q = 0; q < channels_g; q++)
    {
        const float* ptr = group_input + q * cstep;
        for (int i = tid; i < size; i += block_size)
        {
            const double diff = ptr[i] - mean;
            sqsum += diff * diff;
        }
    }
    const double var = groupnorm_block_sum<block_size>(sqsum, variance_sums) / group_area;
    const double inv_stddev = 1.0 / sqrt(var + eps);

    for (int q = 0; q < channels_g; q++)
    {
        const float* ptr = group_input + q * cstep;
        float* outptr = group_output + q * cstep;
        const int channel = channel_begin + q;
        const float pa = gamma ? (float)(inv_stddev * gamma[channel]) : (float)inv_stddev;
        const float pb = gamma ? (float)(-mean * inv_stddev * gamma[channel] + beta[channel]) : (float)(-mean * inv_stddev);
        for (int i = tid; i < size; i += block_size)
            outptr[i] = ptr[i] * pa + pb;
    }
}

__global__ void groupnorm_small_kernel(const float* input, float* output, size_t cstep, int size, int channels_g,
                                       int groups, float eps, const float* gamma, const float* beta)
{
    const int group = blockIdx.x * blockDim.x + threadIdx.x;
    if (group >= groups)
        return;

    const int channel_begin = group * channels_g;
    const int group_area = size * channels_g;
    const float* group_input = input + channel_begin * cstep;
    float* group_output = output + channel_begin * cstep;
    const float anchor = group_input[0];

    double sum = 0.0;
    for (int t = 0; t < group_area; t++)
    {
        const int q = t / size;
        const int i = t - q * size;
        sum += group_input[q * cstep + i] - anchor;
    }
    const double mean = anchor + sum / group_area;

    double sqsum = 0.0;
    for (int t = 0; t < group_area; t++)
    {
        const int q = t / size;
        const int i = t - q * size;
        const double diff = group_input[q * cstep + i] - mean;
        sqsum += diff * diff;
    }

    const double inv_stddev = 1.0 / sqrt(sqsum / group_area + eps);
    for (int t = 0; t < group_area; t++)
    {
        const int q = t / size;
        const int i = t - q * size;
        const int channel = channel_begin + q;
        const float pa = gamma ? (float)(inv_stddev * gamma[channel]) : (float)inv_stddev;
        const float pb = gamma ? (float)(-mean * inv_stddev * gamma[channel] + beta[channel]) : (float)(-mean * inv_stddev);
        group_output[q * cstep + i] = group_input[q * cstep + i] * pa + pb;
    }
}

// Split long spatial planes across blocks. Keep each tile in registers for
// the centered second pass, then merge the moments without subtracting E[x]^2.
struct GroupNormTile
{
    double mean;
    double m2;
    int count;
};

template<int block_size, int items>
static __global__ void groupnorm_tile_kernel(const float* input, size_t cstep, int size, GroupNormTile* partials)
{
    __shared__ double mean_sums[block_size / 32];
    __shared__ double variance_sums[block_size / 32];

    const int start = blockIdx.x * (block_size * items);
    const int count = min(size - start, block_size * items);
    const float* ptr = input + blockIdx.y * cstep + start;
    float values[items];
    double sum = 0.0;
    #pragma unroll
    for (int j = 0; j < items; j++)
    {
        const int i = threadIdx.x + j * block_size;
        values[j] = i < count ? ptr[i] : 0.f;
        sum += values[j];
    }
    sum = groupnorm_block_sum<block_size>(sum, mean_sums);
    const double mean = count == block_size * items ? sum / (block_size * items) : sum / count;

    double m2 = 0.0;
    #pragma unroll
    for (int j = 0; j < items; j++)
    {
        const double delta = values[j] - mean;
        const int i = threadIdx.x + j * block_size;
        if (i < count)
            m2 += delta * delta;
    }
    m2 = groupnorm_block_sum<block_size>(m2, variance_sums);
    if (threadIdx.x == 0)
    {
        GroupNormTile& tile = partials[blockIdx.y * gridDim.x + blockIdx.x];
        tile.mean = mean;
        tile.m2 = m2;
        tile.count = count;
    }
}

template<int block_size>
static __global__ void groupnorm_merge_kernel(const GroupNormTile* partials, int tiles, int size, int channels_g,
                                             float eps, const float* gamma, const float* beta, float2* coeffs)
{
    __shared__ double mean_sums[block_size / 32];
    __shared__ double variance_sums[block_size / 32];

    const int channel_begin = blockIdx.x * channels_g;
    const int entries = tiles * channels_g;
    const int group_area = size * channels_g;
    partials += channel_begin * tiles;
    double sum = 0.0;
    for (int i = threadIdx.x; i < entries; i += block_size)
        sum += partials[i].mean * partials[i].count;
    const double mean = groupnorm_block_sum<block_size>(sum, mean_sums) / group_area;

    // Correct each tile's centered sum of squares for its offset from the group mean.
    double m2 = 0.0;
    for (int i = threadIdx.x; i < entries; i += block_size)
    {
        const double delta = partials[i].mean - mean;
        m2 += partials[i].m2 + delta * delta * partials[i].count;
    }
    const double var = groupnorm_block_sum<block_size>(m2, variance_sums) / group_area;
    const double inv_stddev = 1.0 / sqrt(var + eps);
    for (int q = threadIdx.x; q < channels_g; q += block_size)
    {
        const int channel = channel_begin + q;
        const float pa = gamma ? (float)(inv_stddev * gamma[channel]) : (float)inv_stddev;
        const float pb = gamma ? (float)(-mean * inv_stddev * gamma[channel] + beta[channel]) : (float)(-mean * inv_stddev);
        coeffs[channel] = make_float2(pa, pb);
    }
}

template<int block_size, int items>
static __global__ void groupnorm_apply_kernel(float* data, size_t cstep, int size, const float2* coeffs)
{
    const float2 coeff = coeffs[blockIdx.y];
    const int start = blockIdx.x * (block_size * items);
    const int count = min(size - start, block_size * items);
    float* ptr = data + blockIdx.y * cstep + start;
    #pragma unroll
    for (int j = 0; j < items; j++)
    {
        const int i = threadIdx.x + j * block_size;
        if (i < count)
            ptr[i] = ptr[i] * coeff.x + coeff.y;
    }
}

// With complete 256-element strips the flattened traversal visits each lane's
// values in the same order as the channel loop. Reuse them in both statistics
// and the in-place write. Each strip needs just one pair of affine parameters.
template<int items, typename T>
static __global__ void groupnorm_cached_kernel(T* data, int size, int channels_g, float eps,
                                              const float* gamma, const float* beta)
{
    __shared__ float mean_sums[8];
    __shared__ float variance_sums[8];
    __shared__ float2 coeffs[items];

    const int count = size * channels_g;
    const int strips = count / 256;
    const int tid = threadIdx.x;
    T* ptr = data + (size_t)blockIdx.x * count;
    const float anchor = ptr[0];
    float values[items];
    float sum = 0;
    #pragma unroll
    for (int j = 0; j < items; j++)
    {
        if (j < strips)
        {
            values[j] = (float)ptr[j * 256 + tid];
            sum += values[j] - anchor;
        }
    }
    const float mean = anchor + groupnorm_block_sum<256>(sum, mean_sums) / count;
    float sqsum = 0;
    #pragma unroll
    for (int j = 0; j < items; j++)
    {
        if (j < strips)
        {
            const float diff = values[j] - mean;
            sqsum += diff * diff;
        }
    }
    const float var = groupnorm_block_sum<256>(sqsum, variance_sums) / count;

    if (gamma && tid < strips)
    {
        const int channel = blockIdx.x * channels_g + tid * 256 / size;
        coeffs[tid] = make_float2(gamma[channel], beta[channel]);
    }
    __syncthreads();

    const float scale = 1.f / sqrtf(var + eps);
    #pragma unroll
    for (int j = 0; j < items; j++)
    {
        if (j < strips)
        {
            float result = (values[j] - mean) * scale;
            if (gamma)
                result = __fadd_rn(__fmul_rn(result, coeffs[j].x), coeffs[j].y);
            ptr[j * 256 + tid] = result;
        }
    }
}

template<typename T>
static void groupnorm_cached(T* data, int groups, int size, int channels_g, float eps,
                             const float* gamma, const float* beta, cudaStream_t stream)
{
    if (size * channels_g <= 256 * 16)
        groupnorm_cached_kernel<16><<<groups, 256, 0, stream>>>(data, size, channels_g, eps, gamma, beta);
    else
        groupnorm_cached_kernel<64><<<groups, 256, 0, stream>>>(data, size, channels_g, eps, gamma, beta);
}

// Each block normalizes one group. A dense group can skip all per-element
// stride calculations. On long planes unroll the reads to overlap memory
// requests while keeping the original FP32 accumulation order.
template<typename T, bool dense>
static __global__ void groupnorm_16bit_kernel(T* data, size_t cstep, int size, int channels_g,
                                             float eps, const float* gamma, const float* beta)
{
    __shared__ float mean_sums[8];
    __shared__ float variance_sums[8];
    const int first_channel = blockIdx.x * channels_g;
    T* group_data = data + first_channel * cstep;
    const int count = size * channels_g;
    const float anchor = group_data[0];
    float sum = 0.f;
    #pragma unroll (dense ? 8 : 1)
    for (int t = threadIdx.x; t < count; t += 256)
        sum += (float)group_data[dense ? t : (t / size) * cstep + t % size] - anchor;
    const float mean = anchor + groupnorm_block_sum<256>(sum, mean_sums) / count;

    float sqsum = 0.f;
    #pragma unroll (dense ? 8 : 1)
    for (int t = threadIdx.x; t < count; t += 256)
    {
        const float x = (float)group_data[dense ? t : (t / size) * cstep + t % size] - mean;
        sqsum += x * x;
    }
    const float variance = groupnorm_block_sum<256>(sqsum, variance_sums) / count;
    const float scale = 1.f / sqrtf(variance + eps);
    if (dense)
    {
        for (int q = 0; q < channels_g; q++)
        {
            T* ptr = group_data + q * cstep;
            const float g = gamma ? gamma[first_channel + q] : 1.f;
            const float b = gamma ? beta[first_channel + q] : 0.f;
            #pragma unroll 8
            for (int i = threadIdx.x; i < size; i += 256)
            {
                const float result = ((float)ptr[i] - mean) * scale;
                ptr[i] = gamma ? __fadd_rn(__fmul_rn(result, g), b) : result;
            }
        }
        return;
    }
    for (int t = threadIdx.x; t < count; t += 256)
    {
        const int q = t / size;
        T& value = group_data[q * cstep + t % size];
        float result = ((float)value - mean) * scale;
        if (gamma)
            result = __fadd_rn(__fmul_rn(result, gamma[first_channel + q]), beta[first_channel + q]);
        value = result;
    }
}

template<typename T>
static void groupnorm_16bit(T* data, size_t cstep, int groups, int size, int channels_g, float eps,
                            const float* gamma, const float* beta, cudaStream_t stream)
{
    if (cstep == (size_t)size && size % 256 == 0 && size * channels_g <= 256 * 64)
        groupnorm_cached(data, groups, size, channels_g, eps, gamma, beta, stream);
    else if (cstep == (size_t)size && size >= 256)
        groupnorm_16bit_kernel<T, true><<<groups, 256, 0, stream>>>(data, cstep, size, channels_g, eps, gamma, beta);
    else
        groupnorm_16bit_kernel<T, false><<<groups, 256, 0, stream>>>(data, cstep, size, channels_g, eps, gamma, beta);
}

int GroupNorm_cuda::groupnorm_cuda(const CudaMat& source, CudaMat& input_blob, const char* path, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA GroupNorm %s failed  get_stream returned %d", path, stream_ret);
        return stream_ret;
    }

    if (&source != &input_blob)
    {
        const size_t channel_bytes = (size_t)source.w * source.h * source.d * source.elemsize;
        const cudaError_t copy_err = cudaMemcpy2DAsync(input_blob.gpu_data, input_blob.cstep * input_blob.elemsize,
                                                       source.gpu_data, source.cstep * source.elemsize,
                                                       channel_bytes, source.c, cudaMemcpyDeviceToDevice, stream);
        if (copy_err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA GroupNorm forward failed  input copy failed  %s", cudaGetErrorString(copy_err));
            return -1;
        }
    }

    if (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        return groupnorm_cuda_error(path, "unsupported element size or disabled 16-bit storage");
    if (group <= 0 || channels <= 0 || channels % group != 0)
        return groupnorm_cuda_error(path, "incompatible normalization parameters or shape");
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data))
        return groupnorm_cuda_error(path, "missing device affine weights");

    const int actual_channels = input_blob.dims == 1 ? input_blob.w : input_blob.dims == 2 ? input_blob.h : input_blob.c;
    if (actual_channels != channels)
        return groupnorm_cuda_error(path, "incompatible normalization parameters or shape");

    const int size = input_blob.dims == 1 ? 1 : input_blob.dims == 2 ? input_blob.w : input_blob.w * input_blob.h * input_blob.d;
    const size_t cstep = input_blob.dims == 1 ? 1 : input_blob.dims == 2 ? input_blob.w : input_blob.cstep;
    const int channels_g = channels / group;
    const int group_area = size * channels_g;

    const float* input = static_cast<const float*>(input_blob.gpu_data);
    float* output = static_cast<float*>(input_blob.gpu_data);
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    const float* beta = affine ? static_cast<const float*>(beta_data_cuda.gpu_data) : 0;

    // Both arithmetic settings retain FP32 mean, variance, and affine for 16-bit storage.
    if (input_blob.elemsize == 2u)
    {
        if (opt.use_bf16_storage)
            groupnorm_16bit(static_cast<GroupNormBFloat16*>(input_blob.gpu_data), cstep, group, size, channels_g, eps, gamma, beta, stream);
        else
            groupnorm_16bit(static_cast<__half*>(input_blob.gpu_data), cstep, group, size, channels_g, eps, gamma, beta, stream);
    }
    else if (opt.workspace_cudaallocator && size >= 16384 && channels <= 65535)
    {
        const int threads_per_block = 128;
        const int items = 8;
        const int tiles = (size - 1) / (threads_per_block * items) + 1;
        const dim3 blocks_per_grid(tiles, channels);
        CudaMat workspace;
        workspace.create(tiles * channels + channels, sizeof(GroupNormTile), opt.workspace_cudaallocator);
        if (workspace.empty())
            return groupnorm_cuda_error(path, "tile workspace allocation failed", -100);

        GroupNormTile* partials = static_cast<GroupNormTile*>(workspace.gpu_data);
        float2* coeffs = reinterpret_cast<float2*>(partials + tiles * channels);
        groupnorm_tile_kernel<threads_per_block, items><<<blocks_per_grid, threads_per_block, 0, stream>>>(input, cstep, size, partials);
        cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess)
            return groupnorm_cuda_error(path, cudaGetErrorString(status));

        groupnorm_merge_kernel<threads_per_block><<<group, threads_per_block, 0, stream>>>(partials, tiles, size, channels_g, eps, gamma, beta, coeffs);
        status = cudaGetLastError();
        if (status != cudaSuccess)
            return groupnorm_cuda_error(path, cudaGetErrorString(status));

        groupnorm_apply_kernel<threads_per_block, items><<<blocks_per_grid, threads_per_block, 0, stream>>>(output, cstep, size, coeffs);
        status = cudaGetLastError();
        if (status != cudaSuccess)
            return groupnorm_cuda_error(path, cudaGetErrorString(status));
        return 0;
    }
    else if (group_area <= 32)
    {
        const int threads = 256;
        const int blocks = (group + threads - 1) / threads;
        groupnorm_small_kernel<<<blocks, threads, 0, stream>>>(input, output, cstep, size, channels_g, group, eps, gamma, beta);
    }
    else if (group_area <= 128)
    {
        groupnorm_kernel<32><<<group, 32, 0, stream>>>(input, output, cstep, size, channels_g, eps, gamma, beta);
    }
    else if (group_area <= 1024)
    {
        groupnorm_kernel<128><<<group, 128, 0, stream>>>(input, output, cstep, size, channels_g, eps, gamma, beta);
    }
    else
    {
        groupnorm_kernel<256><<<group, 256, 0, stream>>>(input, output, cstep, size, channels_g, eps, gamma, beta);
    }

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return groupnorm_cuda_error(path, cudaGetErrorString(status));
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
