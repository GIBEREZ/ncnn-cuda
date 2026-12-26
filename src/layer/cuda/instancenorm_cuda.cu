// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct InstanceNormStorage16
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

static __device__ float instancenorm_warp_sum(float sum)
{
    for (int offset = 16; offset > 0; offset /= 2)
        sum += __shfl_down_sync(0xffffffff, sum, offset);

    return sum;
}

template<int block_size>
static __device__ float instancenorm_block_sum(float sum, float* warp_sums)
{
    sum = instancenorm_warp_sum(sum);
    if constexpr (block_size == 32)
        return __shfl_sync(0xffffffff, sum, 0);

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0)
        warp_sums[warp] = sum;
    __syncthreads();

    // Every warp can finish the same tree without a second block barrier.
    if constexpr (block_size == 128)
        return (warp_sums[0] + warp_sums[2]) + (warp_sums[1] + warp_sums[3]);

    sum = lane < block_size / 32 ? warp_sums[lane] : 0.f;
    return __shfl_sync(0xffffffff, instancenorm_warp_sum(sum), 0);
}

// A plane fits in registers when each thread owns at most 'items' values.
// Large planes use additional warps for both FP32 and 16-bit storage.
template<int block_size, int items, typename T>
__global__ __launch_bounds__(block_size) void instancenorm_kernel(const T* input, T* output, size_t cstep, size_t out_cstep,
                                                                  int size, float eps, const float* gamma, const float* beta)
{
    __shared__ float mean_sums[block_size / 32];
    __shared__ float variance_sums[block_size / 32];

    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    const T* ptr = input + q * cstep;
    T* outptr = output + q * out_cstep;

    [[maybe_unused]] float values[items ? items : 1];
    float sum = 0.f;
    if constexpr (items > 0)
    {
        #pragma unroll
        for (int j = 0; j < items; j++)
        {
            const int i = tid + j * block_size;
            values[j] = i < size ? (float)ptr[i] : 0.f;
            sum += values[j];
        }
    }
    else
    {
        #pragma unroll 16
        for (int i = tid; i < size; i += block_size)
            sum += ptr[i];
    }
    const float mean = instancenorm_block_sum<block_size>(sum, mean_sums) / size;

    float sqsum = 0.f;
    if constexpr (items > 0)
    {
        #pragma unroll
        for (int j = 0; j < items; j++)
        {
            const float diff = values[j] - mean;
            if (tid + j * block_size < size)
                sqsum += diff * diff;
        }
    }
    else
    {
        #pragma unroll 16
        for (int i = tid; i < size; i += block_size)
        {
            const float diff = ptr[i] - mean;
            sqsum += diff * diff;
        }
    }
    const float var = instancenorm_block_sum<block_size>(sqsum, variance_sums) / size;

    const float inv_stddev = rsqrtf(var + eps);
    const float a = gamma ? gamma[q] * inv_stddev : inv_stddev;
    const float b = gamma ? __fadd_rn(__fmul_rn(-mean, a), beta[q]) : -mean * a;

    if constexpr (items > 0)
    {
        #pragma unroll
        for (int j = 0; j < items; j++)
        {
            const int i = tid + j * block_size;
            if (i < size)
                outptr[i] = __fadd_rn(__fmul_rn(values[j], a), b);
        }
    }
    else
    {
        #pragma unroll 16
        for (int i = tid; i < size; i += block_size)
            outptr[i] = __fadd_rn(__fmul_rn(ptr[i], a), b);
    }
}

template<typename T>
static int instancenorm_dispatch(const CudaMat& input_blob, CudaMat& output_blob, float eps, const float* gamma, const float* beta, cudaStream_t stream)
{
    const T* input = static_cast<const T*>(input_blob.gpu_data);
    T* output = static_cast<T*>(output_blob.gpu_data);
    const int size = input_blob.w * input_blob.h * input_blob.d;
    const int blocks_per_grid = input_blob.c;
    const size_t cstep = input_blob.cstep;
    const size_t out_cstep = output_blob.cstep;

    if (sizeof(T) == 4 && size <= 128)
        instancenorm_kernel<32, 4><<<blocks_per_grid, 32, 0, stream>>>(input, output, cstep, out_cstep, size, eps, gamma, beta);
    else if (size <= 256)
        instancenorm_kernel<128, 2><<<blocks_per_grid, 128, 0, stream>>>(input, output, cstep, out_cstep, size, eps, gamma, beta);
    else if (size <= 1024)
        instancenorm_kernel<128, 8><<<blocks_per_grid, 128, 0, stream>>>(input, output, cstep, out_cstep, size, eps, gamma, beta);
    else if (size <= 4096)
        instancenorm_kernel<128, 32><<<blocks_per_grid, 128, 0, stream>>>(input, output, cstep, out_cstep, size, eps, gamma, beta);
    else if (size >= 8192)
        instancenorm_kernel<1024, 0><<<blocks_per_grid, 1024, 0, stream>>>(input, output, cstep, out_cstep, size, eps, gamma, beta);
    else
        instancenorm_kernel<128, 0><<<blocks_per_grid, 128, 0, stream>>>(input, output, cstep, out_cstep, size, eps, gamma, beta);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA InstanceNorm %s failed  kernel launch failed  %s", &input_blob == &output_blob ? "inplace" : "forward", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

int InstanceNorm_cuda::instancenorm_cuda(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
{
    cudaStream_t stream = nullptr;
    const int stream_ret = cmd.get_stream(stream);
    if (stream_ret != 0)
    {
        NCNN_LOGE("  *  CUDA InstanceNorm %s failed  get_stream returned %d", &input_blob == &output_blob ? "inplace" : "forward", stream_ret);
        return stream_ret;
    }

    if (!input_blob.gpu_data || input_blob.empty() || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        return -1;
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data || input_blob.c > channels))
        return -1;

    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    const float* beta = affine ? static_cast<const float*>(beta_data_cuda.gpu_data) : 0;

    if (input_blob.elemsize == 2u && opt.use_bf16_storage)
        return instancenorm_dispatch<InstanceNormStorage16<true> >(input_blob, output_blob, eps, gamma, beta, stream);
    if (input_blob.elemsize == 2u)
        return instancenorm_dispatch<InstanceNormStorage16<false> >(input_blob, output_blob, eps, gamma, beta, stream);
    return instancenorm_dispatch<float>(input_blob, output_blob, eps, gamma, beta, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
