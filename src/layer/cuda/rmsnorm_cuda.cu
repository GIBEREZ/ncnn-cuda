// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>
#include <stdint.h>

namespace ncnn {

// Match float32_to_bfloat16(), including ties away from zero.
struct RMSNormBFloat16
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

static __device__ __forceinline__ float rmsnorm_warp_sum(float value)
{
    for (int offset = 16; offset > 0; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);

    return value;
}

template<int block_size>
static __device__ __forceinline__ float rmsnorm_block_sum(float value, float* warp_sums)
{
    value = rmsnorm_warp_sum(value);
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
        value = rmsnorm_warp_sum(value);
        if (lane == 0)
            warp_sums[0] = value;
    }
    __syncthreads();

    return warp_sums[0];
}

template<int block_size, typename T>
static __global__ void rmsnorm_kernel(T* data, size_t cstep, int group_size, int groups_per_channel,
                                      float eps, const float* gamma)
{
    __shared__ float warp_sums[block_size / 32];

    const int group = blockIdx.x;
    const size_t group_offset = (size_t)(group / groups_per_channel) * cstep
                                + (size_t)(group % groups_per_channel) * group_size;
    T* ptr = data + group_offset;

    float sum = 0.f;
    for (int i = threadIdx.x; i < group_size; i += block_size)
    {
        const float v = ptr[i];
        sum = fmaf(v, v, sum);
    }

    sum = rmsnorm_block_sum<block_size>(sum, warp_sums);
    const float scale = rsqrtf(sum / group_size + eps);

    if (gamma)
    {
        for (int i = threadIdx.x; i < group_size; i += block_size)
            ptr[i] = __fmul_rn(__fmul_rn(ptr[i], scale), gamma[i]);
    }
    else
    {
        for (int i = threadIdx.x; i < group_size; i += block_size)
            ptr[i] = __fmul_rn(ptr[i], scale);
    }
}

template<int block_size>
static __global__ void rmsnorm_vec4_kernel(float* data, size_t cstep, int group_size, int groups_per_channel,
                                           float eps, const float* gamma)
{
    __shared__ float warp_sums[block_size / 32];

    const int group = blockIdx.x;
    const size_t group_offset = (size_t)(group / groups_per_channel) * cstep
                                + (size_t)(group % groups_per_channel) * group_size;
    float* ptr = data + group_offset;
    const int group_size4 = group_size / 4;

    float sum0 = 0.f;
    float sum1 = 0.f;
    float sum2 = 0.f;
    float sum3 = 0.f;
    const float4* ptr4 = reinterpret_cast<const float4*>(ptr);
    for (int i = threadIdx.x; i < group_size4; i += block_size)
    {
        const float4 v = ptr4[i];
        sum0 = fmaf(v.x, v.x, sum0);
        sum1 = fmaf(v.y, v.y, sum1);
        sum2 = fmaf(v.z, v.z, sum2);
        sum3 = fmaf(v.w, v.w, sum3);
    }

    float sum = (sum0 + sum1) + (sum2 + sum3);
    sum = rmsnorm_block_sum<block_size>(sum, warp_sums);
    const float scale = rsqrtf(sum / group_size + eps);

    float4* out4 = reinterpret_cast<float4*>(ptr);
    if (gamma)
    {
        const float4* gamma4 = reinterpret_cast<const float4*>(gamma);
        for (int i = threadIdx.x; i < group_size4; i += block_size)
        {
            const float4 v = out4[i];
            const float4 g = gamma4[i];
            out4[i] = make_float4(__fmul_rn(__fmul_rn(v.x, scale), g.x),
                                  __fmul_rn(__fmul_rn(v.y, scale), g.y),
                                  __fmul_rn(__fmul_rn(v.z, scale), g.z),
                                  __fmul_rn(__fmul_rn(v.w, scale), g.w));
        }
    }
    else
    {
        for (int i = threadIdx.x; i < group_size4; i += block_size)
        {
            const float4 v = out4[i];
            out4[i] = make_float4(__fmul_rn(v.x, scale), __fmul_rn(v.y, scale),
                                  __fmul_rn(v.z, scale), __fmul_rn(v.w, scale));
        }
    }
}

template<int block_size>
static void rmsnorm_launch(float* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                           float eps, const float* gamma, cudaStream_t stream)
{
    if (group_size % 4 == 0)
        rmsnorm_vec4_kernel<block_size><<<groups, block_size, 0, stream>>>(data, cstep, group_size, groups_per_channel, eps, gamma);
    else
        rmsnorm_kernel<block_size><<<groups, block_size, 0, stream>>>(data, cstep, group_size, groups_per_channel, eps, gamma);
}

// FP16 arithmetic is a permission. Statistics and affine stay in FP32 for both settings.
template<int block_size, typename T>
static void rmsnorm_launch(T* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                           float eps, const float* gamma, cudaStream_t stream)
{
    rmsnorm_kernel<block_size><<<groups, block_size, 0, stream>>>(data, cstep, group_size, groups_per_channel, eps, gamma);
}

template<typename T>
static void rmsnorm_dispatch(T* data, size_t cstep, int groups, int group_size, int groups_per_channel,
                             float eps, const float* gamma, cudaStream_t stream)
{
    if (group_size <= 32)
        rmsnorm_launch<32>(data, cstep, groups, group_size, groups_per_channel, eps, gamma, stream);
    else if (group_size <= 128)
        rmsnorm_launch<128>(data, cstep, groups, group_size, groups_per_channel, eps, gamma, stream);
    else
        rmsnorm_launch<256>(data, cstep, groups, group_size, groups_per_channel, eps, gamma, stream);
}

template<typename T, int pack>
struct alignas(pack * sizeof(T)) RMSNormVector
{
    T v[pack];
};

// Keep the scalar kernel's reduction order, including the trees used by
// fused RoPE and AdaLN. Each vector covers adjacent lanes of a logical warp.
template<typename T, int pack, int rounds>
static __global__ void rmsnorm_inplace_cached_kernel(T* data, int groups, int width, float eps, const float* gamma)
{
    constexpr int threads_per_row = rounds == 1 ? 32 : 128;
    constexpr int lanes = 32 / pack;
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= groups)
        return;

    typedef RMSNormVector<T, pack> Vec;
    typedef RMSNormVector<float, pack> Weight;
    const int tid = threadIdx.x;
    Vec* ptr = reinterpret_cast<Vec*>(data + (size_t)row * width) + tid;
    Vec values[rounds];
    float sums[pack] = {};
    #pragma unroll
    for (int i = 0; i < rounds; ++i)
    {
        if (i * threads_per_row * pack < width)
        {
            values[i] = ptr[i * threads_per_row];
            #pragma unroll
            for (int j = 0; j < pack; ++j)
            {
                const float x = values[i].v[j];
                sums[j] = fmaf(x, x, sums[j]);
            }
        }
    }

    #pragma unroll
    for (int offset = lanes / 2; offset > 0; offset /= 2)
    {
        #pragma unroll
        for (int j = 0; j < pack; ++j)
            sums[j] += __shfl_down_sync(0xffffffff, sums[j], offset);
    }
    if constexpr (pack == 4)
    {
        sums[0] += sums[2];
        sums[1] += sums[3];
    }
    float sum = sums[0] + sums[1];
    if constexpr (rounds == 1)
    {
        // Each warp owns a complete short row, including the last partial block.
        #pragma unroll
        for (int offset = 16; offset >= lanes; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    else
    {
        // Eight partial sums per 256 values. Every warp reads the same eight
        // numbers so a second block barrier is unnecessary.
        __shared__ float partial[8];
        if (tid % lanes == 0)
            partial[tid / lanes] = sum;
        __syncthreads();
        sum = partial[tid % 8];
        #pragma unroll
        for (int offset = 4; offset > 0; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset);
    }

    const float scale = rsqrtf(__shfl_sync(0xffffffff, sum, 0) / width + eps);
    #pragma unroll
    for (int i = 0; i < rounds; ++i)
    {
        if (i * threads_per_row * pack < width)
        {
            Weight g;
            if (gamma)
                g = reinterpret_cast<const Weight*>(gamma)[tid + i * threads_per_row];
            Vec out;
            #pragma unroll
            for (int j = 0; j < pack; ++j)
            {
                const float x = __fmul_rn((float)values[i].v[j], scale);
                out.v[j] = gamma ? __fmul_rn(x, g.v[j]) : x;
            }
            ptr[i * threads_per_row] = out;
        }
    }
}

template<typename T>
static void rmsnorm_dispatch16(const CudaMat& input_blob, int groups, int width, int groups_per_channel, float eps, const float* gamma, cudaStream_t stream)
{
    T* data = static_cast<T*>(input_blob.gpu_data);
    // A dense sequence of complete vectors needs no per-row channel division.
    // Non-owning views can start at an offset inside an allocation.
    const bool dense = input_blob.c == 1 || input_blob.cstep == (size_t)width * groups_per_channel;
    const bool aligned = input_blob.refcount || (uintptr_t)data % (4 * sizeof(T)) == 0;
    if (dense && aligned && (width == 64 || width == 128))
    {
        const dim3 threads_per_block(32, 4);
        const int blocks_per_grid = (groups - 1) / 4 + 1;
        if (width == 64)
            rmsnorm_inplace_cached_kernel<T, 2, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, groups, width, eps, gamma);
        else
            rmsnorm_inplace_cached_kernel<T, 4, 1><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, groups, width, eps, gamma);
    }
    else if (dense && aligned && groups >= 128 && width % 256 == 0 && width <= 16 * 256)
    {
        const int threads_per_block = 128;
        const int blocks_per_grid = groups;
        if (width <= 8 * 256)
            rmsnorm_inplace_cached_kernel<T, 2, 8><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, groups, width, eps, gamma);
        else
            rmsnorm_inplace_cached_kernel<T, 2, 16><<<blocks_per_grid, threads_per_block, 0, stream>>>(data, groups, width, eps, gamma);
    }
    else
    {
        rmsnorm_dispatch(data, input_blob.cstep, groups, width, groups_per_channel, eps, gamma, stream);
    }
}

// Retain the rounding at each former Gemm, RMSNorm and BinaryOp boundary
// without materializing the six L x width modulation matrices.
template<typename T>
static __device__ __forceinline__ float adaln_round(float x)
{
    T y;
    y = x;
    return y;
}

template<typename T, int pack>
struct alignas(pack * sizeof(T)) AdaLNVector
{
    T v[pack];
};

template<typename T, int pack>
static __device__ __forceinline__ AdaLNVector<T, pack> adaln_parameter(const T* selector, int k, int selected,
                                                                      const AdaLNVector<T, pack>* table,
                                                                      const AdaLNVector<T, pack>* bias, int stride)
{
    AdaLNVector<T, pack> value = *bias;
    if (selected >= 0)
    {
        const AdaLNVector<T, pack> row = table[(size_t)selected * stride];
        #pragma unroll
        for (int i = 0; i < pack; i++)
            value.v[i] = (float)value.v[i] + (float)row.v[i];
        return value;
    }

    float sum[pack];
    #pragma unroll
    for (int i = 0; i < pack; i++)
        sum[i] = value.v[i];
    for (int j = 0; j < k; j++)
    {
        const AdaLNVector<T, pack> row = table[(size_t)j * stride];
        #pragma unroll
        for (int i = 0; i < pack; i++)
            sum[i] = fmaf((float)selector[j], (float)row.v[i], sum[i]);
    }
    #pragma unroll
    for (int i = 0; i < pack; i++)
        value.v[i] = sum[i];
    return value;
}

template<typename T, int pack, bool gated>
static __global__ void rmsnorm_adaln_kernel(const T* input, const T* residual, const T* selector, const T* table,
                                             const T* bias, T* output, int width, int k, float eps, const float* gamma)
{
    const int row = blockIdx.x;
    const size_t offset = (size_t)row * width;
    input += offset;
    selector += (size_t)row * k;

    // A one-hot selector reduces the projection to a gather. Mixed selectors
    // use the same FP32 dot product and bias order as the narrow Gemm.
    const int lane = threadIdx.x % 32;
    const float weight = lane < k ? (float)selector[lane] : 0.f;
    const unsigned int active = __ballot_sync(0xffffffff, weight != 0.f);
    const unsigned int ones = __ballot_sync(0xffffffff, weight == 1.f);
    const int selected = active == ones && __popc(ones) == 1 ? __ffs(ones) - 1 : -1;

    float inv_rms = 0.f;
    if constexpr (!gated)
    {
        // Keep the existing reduction order, also for short rows.
        __shared__ float warp_sums[8];
        float sum = 0.f;
        for (int col = threadIdx.x; col < width; col += 256)
        {
            const float x = input[col];
            sum = fmaf(x, x, sum);
        }
        sum = rmsnorm_block_sum<256>(sum, warp_sums);
        inv_rms = rsqrtf(sum / width + eps);
    }

    typedef AdaLNVector<T, pack> Vec;
    const int n = width / pack;
    const Vec* params = reinterpret_cast<const Vec*>(table);
    const Vec* add = reinterpret_cast<const Vec*>(bias);
    for (int col = threadIdx.x; col < n; col += 256)
    {
        const Vec x = reinterpret_cast<const Vec*>(input)[col];
        Vec y;
        if constexpr (gated)
        {
            const int g = 2 * n + col;
            const Vec gate = adaln_parameter(selector, k, selected, params + g, add + g, 6 * n);
            const Vec skip = reinterpret_cast<const Vec*>(residual + offset)[col];
            #pragma unroll
            for (int i = 0; i < pack; i++)
                y.v[i] = adaln_round<T>((float)x.v[i] * (float)gate.v[i]) + (float)skip.v[i];
        }
        else
        {
            const Vec shift = adaln_parameter(selector, k, selected, params + col, add + col, 6 * n);
            const Vec scale = adaln_parameter(selector, k, selected, params + n + col, add + n + col, 6 * n);
            #pragma unroll
            for (int i = 0; i < pack; i++)
            {
                float norm = __fmul_rn((float)x.v[i], inv_rms);
                if (gamma)
                    norm = __fmul_rn(norm, gamma[col * pack + i]);
                const float scaled = adaln_round<T>(norm) * (float)scale.v[i];
                y.v[i] = adaln_round<T>(scaled) + (float)shift.v[i];
            }
        }
        reinterpret_cast<Vec*>(output + offset)[col] = y;
    }
}

template<typename T, int pack>
static void launch_adaln(const CudaMat& input, const CudaMat* residual, const CudaMat& selector, const CudaMat& table,
                         const CudaMat& bias, int branch, CudaMat& output, float eps, const float* gamma, cudaStream_t stream)
{
    const T* x = static_cast<const T*>(input.gpu_data);
    const T* weights = static_cast<const T*>(selector.gpu_data);
    const T* params = static_cast<const T*>(table.gpu_data) + branch * 3 * input.w;
    const T* add = static_cast<const T*>(bias.gpu_data) + branch * 3 * input.w;
    T* y = static_cast<T*>(output.gpu_data);
    const int blocks_per_grid = input.h;
    const int threads_per_block = 256;
    if (residual)
        rmsnorm_adaln_kernel<T, pack, true><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            x, static_cast<const T*>(residual->gpu_data), weights, params, add, y, input.w, selector.w, eps, gamma);
    else
        rmsnorm_adaln_kernel<T, pack, false><<<blocks_per_grid, threads_per_block, 0, stream>>>(
            x, 0, weights, params, add, y, input.w, selector.w, eps, gamma);
}

int RMSNorm_cuda::rmsnorm_adaln_cuda(const CudaMat& input_blob, const CudaMat* residual, const CudaMat& selector, const CudaMat& table,
                                     const CudaMat& bias, int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA RMSNorm forward failed  get_stream returned %d", stream_ret);
        return stream_ret;
    }

    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    // The tiled executor can pass non-owning views with an offset.
    const auto aligned = [](const CudaMat& x) { return x.refcount || (uintptr_t)x.gpu_data % 8 == 0; };
    const bool vectorized = input_blob.w % 4 == 0 && aligned(input_blob) && aligned(table) && aligned(bias) && (!residual || aligned(*residual));
    if (opt.use_bf16_storage)
    {
        if (vectorized)
            launch_adaln<RMSNormBFloat16, 4>(input_blob, residual, selector, table, bias, branch, output_blob, eps, gamma, stream);
        else
            launch_adaln<RMSNormBFloat16, 1>(input_blob, residual, selector, table, bias, branch, output_blob, eps, gamma, stream);
    }
    else
    {
        if (vectorized)
            launch_adaln<__half, 4>(input_blob, residual, selector, table, bias, branch, output_blob, eps, gamma, stream);
        else
            launch_adaln<__half, 1>(input_blob, residual, selector, table, bias, branch, output_blob, eps, gamma, stream);
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return rmsnorm_cuda_error("forward", cudaGetErrorString(status));
    return 0;
}

int RMSNorm_cuda::rmsnorm_cuda(const CudaMat& source, CudaMat& input_blob, const char* path, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA RMSNorm %s failed  get_stream returned %d", path, stream_ret);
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
            NCNN_LOGE("  *  CUDA RMSNorm forward failed  input copy failed  %s", cudaGetErrorString(copy_err));
            return -1;
        }
    }

    if (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
        return rmsnorm_cuda_error(path, "unsupported element size or disabled 16-bit storage");
    if (affine && !gamma_data_cuda.gpu_data)
        return rmsnorm_cuda_error(path, "missing device affine weights");

    const int dims = input_blob.dims;
    const int w = input_blob.w;
    const int h = input_blob.h;
    const int d = input_blob.d;
    const int channels = input_blob.c;

    int group_size = 0;
    int groups_per_channel = 0;

    if (dims == 1)
    {
        group_size = w;
        groups_per_channel = 1;
    }
    else if (dims == 2)
    {
        group_size = w;
        groups_per_channel = h;
    }
    else if (dims == 3)
    {
        if (affine_size == w)
        {
            group_size = w;
            groups_per_channel = h;
        }
        else
        {
            group_size = w * h;
            groups_per_channel = 1;
        }
    }
    else if (dims == 4)
    {
        if (affine_size == w)
        {
            group_size = w;
            groups_per_channel = d * h;
        }
        else if (affine_size == w * h)
        {
            group_size = w * h;
            groups_per_channel = d;
        }
        else
        {
            group_size = w * h * d;
            groups_per_channel = 1;
        }
    }
    else
    {
        return rmsnorm_cuda_error(path, "incompatible normalization parameters or shape");
    }

    if (group_size <= 0 || groups_per_channel <= 0 || channels <= 0 || (affine && group_size != affine_size))
        return rmsnorm_cuda_error(path, "incompatible normalization parameters or shape");

    const int groups = channels * groups_per_channel;
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;

    if (input_blob.elemsize == 4u)
        rmsnorm_dispatch(static_cast<float*>(input_blob.gpu_data), input_blob.cstep, groups, group_size, groups_per_channel, eps, gamma, stream);
    else if (opt.use_bf16_storage)
        rmsnorm_dispatch16<RMSNormBFloat16>(input_blob, groups, group_size, groups_per_channel, eps, gamma, stream);
    else
        rmsnorm_dispatch16<__half>(input_blob, groups, group_size, groups_per_channel, eps, gamma, stream);

    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        return rmsnorm_cuda_error(path, cudaGetErrorString(status));
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
