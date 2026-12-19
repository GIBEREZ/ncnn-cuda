// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "lrn_cuda.h"

#include <cuda_runtime.h>

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct LRNStorage16
{
    unsigned short bits;

    static __device__ float decode(unsigned short bits)
    {
        return bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    }

    static __device__ unsigned short encode(float value)
    {
        return bf16 ? (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(value));
    }

    __device__ operator float() const { return decode(bits); }
    __device__ void operator=(float value) { bits = encode(value); }
};

static __device__ __forceinline__ float4 lrn_load_float4(const float* ptr, int remaining)
{
    if (remaining >= 4)
        return *reinterpret_cast<const float4*>(ptr);

    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (remaining > 0)
        v.x = ptr[0];
    if (remaining > 1)
        v.y = ptr[1];
    if (remaining > 2)
        v.z = ptr[2];
    return v;
}

static __device__ __forceinline__ void lrn_store_float4(float* ptr, const float4& v, int remaining)
{
    if (remaining >= 4)
    {
        *reinterpret_cast<float4*>(ptr) = v;
        return;
    }

    if (remaining > 0)
        ptr[0] = v.x;
    if (remaining > 1)
        ptr[1] = v.y;
    if (remaining > 2)
        ptr[2] = v.z;
}

// Only I/O uses 16-bit storage. Window snapshots and sums stay in FP32.
template<bool bf16>
static __device__ __forceinline__ float4 lrn_load_float4(const LRNStorage16<bf16>* ptr, int remaining)
{
    if (remaining >= 4)
    {
        using Storage = LRNStorage16<bf16>;
        const ushort4 v = *reinterpret_cast<const ushort4*>(ptr);
        return make_float4(Storage::decode(v.x), Storage::decode(v.y), Storage::decode(v.z), Storage::decode(v.w));
    }

    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    if (remaining > 0)
        v.x = ptr[0];
    if (remaining > 1)
        v.y = ptr[1];
    if (remaining > 2)
        v.z = ptr[2];
    return v;
}

template<bool bf16>
static __device__ __forceinline__ void lrn_store_float4(LRNStorage16<bf16>* ptr, const float4& v, int remaining)
{
    if (remaining >= 4)
    {
        using Storage = LRNStorage16<bf16>;
        *reinterpret_cast<ushort4*>(ptr) = make_ushort4(Storage::encode(v.x), Storage::encode(v.y),
                                                       Storage::encode(v.z), Storage::encode(v.w));
        return;
    }

    if (remaining > 0)
        ptr[0] = v.x;
    if (remaining > 1)
        ptr[1] = v.y;
    if (remaining > 2)
        ptr[2] = v.z;
}

// Small channel counts leave most lanes idle when a warp owns one position.
template<class T>
__global__ void lrn_across_small_kernel(const T* input, T* output,
                                        int size, size_t cstep, int channels,
                                        int head, int tail, float alpha_div_size, float beta, float bias)
{
    const unsigned int position = blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= (unsigned int)size)
        return;

    float values[4];
    float squares[4];
    for (int q = 0; q < channels; q++)
    {
        values[q] = input[q * cstep + position];
        squares[q] = values[q] * values[q];
    }

    for (int q = 0; q < channels; q++)
    {
        float sum = 0.f;
        const int begin = max(0, q - head);
        const int end = min(channels - 1, q + tail);
        for (int p = begin; p <= end; p++)
            sum += squares[p];

        output[q * cstep + position] = values[q] * powf(bias + alpha_div_size * sum, -beta);
    }
}

// A block owns all channels at its spatial positions, even for in-place LRN.
// Adjacent lanes read contiguous positions. Each thread keeps four centers in
// registers and only needs the two nearest squares from each neighboring group.
template<class T>
__global__ void lrn_across_five_kernel(const T* input, T* output, int size, size_t cstep, int channels,
                                       float alpha_div_size, float beta, float bias)
{
    extern __shared__ float4 channel_squares[];

    const unsigned int position = blockIdx.x * blockDim.x + threadIdx.x;
    const int channel = threadIdx.y * 4;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const size_t offset = channel * cstep + position;

    float values[4];
    float window[8] = {};
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        const float value = position < (unsigned int)size && channel + i < channels ? (float)input[offset + i * cstep] : 0.f;
        values[i] = value;
        window[i + 2] = __fmul_rn(value, value);
    }

    channel_squares[tid] = make_float4(window[2], window[3], window[4], window[5]);
    __syncthreads();
    if (position >= (unsigned int)size)
        return;

    if (threadIdx.y > 0)
    {
        const float4 prev = channel_squares[tid - blockDim.x];
        window[0] = prev.z;
        window[1] = prev.w;
    }
    if (threadIdx.y + 1 < blockDim.y)
    {
        const float4 next = channel_squares[tid + blockDim.x];
        window[6] = next.x;
        window[7] = next.y;
    }

    // Recompute each ordered sum to avoid cancellation when a large term leaves.
    #pragma unroll
    for (int i = 0; i < 4; i++)
    {
        float sum = window[i];
        #pragma unroll
        for (int j = 1; j < 5; j++)
            sum += window[i + j];

        if (channel + i < channels)
            output[offset + i * cstep] = values[i] * powf(bias + alpha_div_size * sum, -beta);
    }
}

template<int WARPS_PER_BLOCK, class T>
__global__ void lrn_across_channel_kernel(const T* input, T* output,
                                          int size, size_t cstep, int channels,
                                          int head, int tail, float alpha_div_size, float beta, float bias,
                                          int vector_count)
{
    extern __shared__ float square_cache[];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int vector_index = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (vector_index >= vector_count)
        return;

    float* warp_square = square_cache + warp * 4 * channels;
    const int position = vector_index * 4;
    const int remaining = size - (int)position;

    for (int q = lane; q < channels; q += 32)
    {
        const float4 value = lrn_load_float4(input + q * cstep + position, remaining);
        warp_square[0 * channels + q] = value.x * value.x;
        warp_square[1 * channels + q] = value.y * value.y;
        warp_square[2 * channels + q] = value.z * value.z;
        warp_square[3 * channels + q] = value.w * value.w;
    }
    __syncwarp();

    // Each warp snapshots every channel at its positions before writing in-place.
    for (int q = lane; q < channels; q += 32)
    {
        float sum_x = 0.f;
        float sum_y = 0.f;
        float sum_z = 0.f;
        float sum_w = 0.f;

        const int begin = max(0, q - head);
        const int end = min(channels - 1, q + tail);
        for (int p = begin; p <= end; p++)
        {
            sum_x += warp_square[0 * channels + p];
            sum_y += warp_square[1 * channels + p];
            sum_z += warp_square[2 * channels + p];
            sum_w += warp_square[3 * channels + p];
        }

        const float4 value = lrn_load_float4(input + q * cstep + position, remaining);
        const float4 scaled = make_float4(
            value.x * powf(bias + alpha_div_size * sum_x, -beta),
            value.y * powf(bias + alpha_div_size * sum_y, -beta),
            value.z * powf(bias + alpha_div_size * sum_z, -beta),
            value.w * powf(bias + alpha_div_size * sum_w, -beta));
        lrn_store_float4(output + q * cstep + position, scaled, remaining);
    }
}

template<class T>
__global__ void lrn_square_kernel(const T* input, float* square, int size, size_t cstep,
                                  unsigned int tiles)
{
    const int q = blockIdx.x / tiles;
    const unsigned int position = (blockIdx.x % tiles * blockDim.x + threadIdx.x) * 4;
    if (position >= (unsigned int)size)
        return;

    const int remaining = size - (int)position;
    const float4 value = lrn_load_float4(input + q * cstep + position, remaining);
    const float4 result = make_float4(value.x * value.x, value.y * value.y,
                                      value.z * value.z, value.w * value.w);
    lrn_store_float4(square + q * cstep + position, result, remaining);
}

template<class T>
__global__ void lrn_across_workspace_kernel(const T* input, const float* square, T* output,
                                            int size, size_t cstep, int channels,
                                            unsigned int tiles, int head, int tail,
                                            float alpha_div_size, float beta, float bias)
{
    const int q = blockIdx.x / tiles;
    const unsigned int position = (blockIdx.x % tiles * blockDim.x + threadIdx.x) * 4;
    if (position >= (unsigned int)size)
        return;

    const int remaining = size - (int)position;
    const float4 value = lrn_load_float4(input + q * cstep + position, remaining);
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);

    const int begin = max(0, q - head);
    const int end = q + min(tail, channels - 1 - q);
    for (int p = begin; p <= end; p++)
    {
        const float4 squared = lrn_load_float4(square + p * cstep + position, remaining);
        sum.x += squared.x;
        sum.y += squared.y;
        sum.z += squared.z;
        sum.w += squared.w;
    }

    const float4 result = make_float4(
        value.x * powf(bias + alpha_div_size * sum.x, -beta),
        value.y * powf(bias + alpha_div_size * sum.y, -beta),
        value.z * powf(bias + alpha_div_size * sum.z, -beta),
        value.w * powf(bias + alpha_div_size * sum.w, -beta));
    lrn_store_float4(output + q * cstep + position, result, remaining);
}

template<bool WINDOW_3>
static __device__ __forceinline__ float lrn_within_sum(const float* square, int w, int h, int x, int y,
                                                       int head, int tail)
{
    float sum = 0.f;
    if (WINDOW_3 && x > 0 && x < w - 1 && y > 0 && y < h - 1)
    {
        #pragma unroll
        for (int ky = -1; ky <= 1; ky++)
        {
            const float* row = square + (y + ky) * w + x;
            sum += row[-1];
            sum += row[0];
            sum += row[1];
        }
    }
    else
    {
        const int begin_y = max(0, y - head);
        const int end_y = y + min(tail, h - 1 - y);
        const int begin_x = max(0, x - head);
        const int end_x = x + min(tail, w - 1 - x);
        for (int iy = begin_y; iy <= end_y; iy++)
        {
            for (int ix = begin_x; ix <= end_x; ix++)
                sum += square[iy * w + ix];
        }
    }
    return sum;
}

template<bool WINDOW_3, class T>
__global__ void lrn_within_shared_kernel(const T* input, T* output, int w, int h, size_t cstep,
                                         int head, int tail, float alpha_div_size, float beta, float bias)
{
    extern __shared__ float square[];

    // A block owns the channel and snapshots the entire plane before writing it.
    const size_t offset = blockIdx.x * cstep;
    const int size = w * h;
    for (int i = threadIdx.x; i < size; i += blockDim.x)
    {
        const float value = input[offset + i];
        square[i] = value * value;
    }
    __syncthreads();

    for (int i = threadIdx.x; i < size; i += blockDim.x)
    {
        const float sum = lrn_within_sum<WINDOW_3>(square, w, h, i % w, i / w, head, tail);
        output[offset + i] = input[offset + i] * powf(bias + alpha_div_size * sum, -beta);
    }
}

template<bool WINDOW_3, class T>
__global__ void lrn_within_workspace_kernel(const T* input, const float* square,
                                            T* output, int w, int h, size_t cstep,
                                            unsigned int tiles_x, unsigned int tiles_per_channel,
                                            int head, int tail, float alpha_div_size, float beta, float bias)
{
    const int q = blockIdx.x / tiles_per_channel;
    const unsigned int tile = blockIdx.x % tiles_per_channel;
    const unsigned int x = tile % tiles_x * blockDim.x + threadIdx.x;
    const unsigned int y = tile / tiles_x * blockDim.y + threadIdx.y;
    if (x >= (unsigned int)w || y >= (unsigned int)h)
        return;

    const float sum = lrn_within_sum<WINDOW_3>(square + q * cstep, w, h, x, y, head, tail);
    const size_t index = q * cstep + (size_t)y * w + x;
    output[index] = input[index] * powf(bias + alpha_div_size * sum, -beta);
}

static int lrn_check_cuda(cudaError_t error, const char* path, const char* operation, int ret = -1)
{
    if (error == cudaSuccess)
        return 0;

    NCNN_LOGE("  *  CUDA LRN %s failed  %s: %s", path, operation, cudaGetErrorString(error));
    return ret;
}

template<class T>
static int lrn_cuda_launch(const CudaMat& input_blob, CudaMat& output_blob, int region_type, int local_size,
                           float alpha, float beta, float bias, const char* path)
{
    const int w = input_blob.w;
    const int h = input_blob.h;
    const int size = w * h;
    const int channels = input_blob.c;
    const size_t cstep = input_blob.cstep;
    const T* input = static_cast<const T*>(input_blob.gpu_data);
    T* output = static_cast<T*>(output_blob.gpu_data);
    const cudaStream_t stream = cudaStreamLegacy;

    // CPU LRN normalizes the first w*h values per channel. Keep the rest of
    // a four-dimensional input when the destination is separate.
    if (input != output && input_blob.d > 1)
    {
        const cudaError_t error = cudaMemcpy2DAsync(output + size, cstep * sizeof(T),
                                                    input + size, cstep * sizeof(T),
                                                    (size_t)size * (input_blob.d - 1) * sizeof(T),
                                                    channels, cudaMemcpyDeviceToDevice, stream);
        const int ret = lrn_check_cuda(error, path, "copy of unnormalized depth planes");
        if (ret != 0)
            return ret;
    }

    const bool across = region_type == LRN::NormRegion_ACROSS_CHANNELS;
    const int head = local_size / 2;
    const int tail = (local_size - 1) / 2;
    const float divisor = across ? (float)local_size : (float)((long long)local_size * local_size);
    const float alpha_div_size = alpha / divisor;

    if (across && channels <= 4)
    {
        const unsigned int block_size = 128;
        lrn_across_small_kernel<<<((unsigned int)size + block_size - 1) / block_size, block_size, 0, stream>>>(
            input, output, size, cstep, channels, head, tail, alpha_div_size, beta, bias);
        return lrn_check_cuda(cudaGetLastError(), path, "small across-channel kernel launch");
    }

    if (across && local_size == 5 && channels <= 512)
    {
        // Keep at most 512 threads per block while covering an entire channel column.
        const unsigned int positions = channels <= 64 ? 16 : channels <= 256 ? 8 : 4;
        const dim3 threads_per_block(positions, (channels + 3) / 4);
        const unsigned int blocks_per_grid = ((unsigned int)size + positions - 1) / positions;
        const size_t shared_bytes = threads_per_block.x * threads_per_block.y * sizeof(float4);
        lrn_across_five_kernel<<<blocks_per_grid, threads_per_block, shared_bytes, stream>>>(
            input, output, size, cstep, channels, alpha_div_size, beta, bias);
        return lrn_check_cuda(cudaGetLastError(), path, "five-point across-channel kernel launch");
    }

    if (across && channels <= 3072)
    {
        const size_t bytes_per_warp = (size_t)4 * channels * sizeof(float);
        const int vector_count = ((unsigned int)size + 3) / 4;
        if (channels <= 768)
        {
            lrn_across_channel_kernel<4><<<(vector_count + 3) / 4, 128, 4 * bytes_per_warp, stream>>>(
                input, output, size, cstep, channels, head, tail, alpha_div_size, beta, bias, vector_count);
        }
        else if (channels <= 1536)
        {
            lrn_across_channel_kernel<2><<<(vector_count + 1) / 2, 64, 2 * bytes_per_warp, stream>>>(
                input, output, size, cstep, channels, head, tail, alpha_div_size, beta, bias, vector_count);
        }
        else
        {
            lrn_across_channel_kernel<1><<<vector_count, 32, bytes_per_warp, stream>>>(
                input, output, size, cstep, channels, head, tail, alpha_div_size, beta, bias, vector_count);
        }
        return lrn_check_cuda(cudaGetLastError(), path, "across-channel kernel launch");
    }

    if (!across && size <= 4096 && local_size <= 5)
    {
        const int block_size = 256;
        const size_t shared_bytes = (size_t)size * sizeof(float);
        if (local_size == 3)
        {
            lrn_within_shared_kernel<true><<<channels, block_size, shared_bytes, stream>>>(
                input, output, w, h, cstep, head, tail, alpha_div_size, beta, bias);
        }
        else
        {
            lrn_within_shared_kernel<false><<<channels, block_size, shared_bytes, stream>>>(
                input, output, w, h, cstep, head, tail, alpha_div_size, beta, bias);
        }
        return lrn_check_cuda(cudaGetLastError(), path, "within-channel shared kernel launch");
    }

    float* square = 0;
    const size_t bytes = cstep * channels * sizeof(float);
    bool stream_ordered = false;
#if CUDART_VERSION >= 11020
    cudaError_t error = cudaMallocAsync(reinterpret_cast<void**>(&square), bytes, stream);
    stream_ordered = error == cudaSuccess;
    if (error == cudaErrorNotSupported)
    {
        // Clear the unsupported allocation status before checking kernel launches.
        cudaGetLastError();
        error = cudaMalloc(reinterpret_cast<void**>(&square), bytes);
    }
#else
    cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&square), bytes);
#endif
    int ret = lrn_check_cuda(error, path, "square workspace allocation", -100);
    if (ret != 0)
        return ret;

    // The current device's legacy stream orders allocation, both kernels and
    // release. No workspace survives a call or belongs to a host thread.
    const unsigned int block_size = 256;
    const unsigned int tiles = ((unsigned int)size + block_size * 4 - 1) / (block_size * 4);
    lrn_square_kernel<<<tiles * channels, block_size, 0, stream>>>(input, square, size, cstep, tiles);
    ret = lrn_check_cuda(cudaGetLastError(), path, "square kernel launch");
    if (ret == 0 && across)
    {
        lrn_across_workspace_kernel<<<tiles * channels, block_size, 0, stream>>>(
            input, square, output, size, cstep, channels, tiles,
            head, tail, alpha_div_size, beta, bias);
        ret = lrn_check_cuda(cudaGetLastError(), path, "large across-channel kernel launch");
    }
    else if (ret == 0)
    {
        const dim3 block(32, 8);
        const unsigned int tiles_x = ((unsigned int)w + block.x - 1) / block.x;
        const unsigned int tiles_y = ((unsigned int)h + block.y - 1) / block.y;
        const unsigned int tiles_per_channel = tiles_x * tiles_y;
        const unsigned int blocks = tiles_per_channel * channels;
        if (local_size == 3)
        {
            lrn_within_workspace_kernel<true><<<blocks, block, 0, stream>>>(
                input, square, output, w, h, cstep, tiles_x, tiles_per_channel,
                head, tail, alpha_div_size, beta, bias);
        }
        else
        {
            lrn_within_workspace_kernel<false><<<blocks, block, 0, stream>>>(
                input, square, output, w, h, cstep, tiles_x, tiles_per_channel,
                head, tail, alpha_div_size, beta, bias);
        }
        ret = lrn_check_cuda(cudaGetLastError(), path, "within-channel kernel launch");
    }

#if CUDART_VERSION >= 11020
    error = stream_ordered ? cudaFreeAsync(square, stream) : cudaFree(square);
#else
    error = cudaFree(square);
#endif
    const int free_ret = lrn_check_cuda(error, path, "square workspace release");
    return ret != 0 ? ret : free_ret;
}

int lrn_cuda(const CudaMat& input_blob, CudaMat& output_blob,
             int region_type, int local_size, float alpha, float beta, float bias, const char* path, const Option& opt)
{
    if (input_blob.elemsize == sizeof(float))
        return lrn_cuda_launch<float>(input_blob, output_blob, region_type, local_size, alpha, beta, bias, path);

    if (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))
    {
        NCNN_LOGE("  *  CUDA LRN %s failed  invalid 16-bit storage options", path);
        return -1;
    }

    if (opt.use_bf16_storage)
        return lrn_cuda_launch<LRNStorage16<true>>(input_blob, output_blob, region_type, local_size, alpha, beta, bias, path);
    return lrn_cuda_launch<LRNStorage16<false>>(input_blob, output_blob, region_type, local_size, alpha, beta, bias, path);
}

} // namespace ncnn
#endif // NCNN_CUDA
