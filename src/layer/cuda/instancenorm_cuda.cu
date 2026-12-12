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
    if (block_size == 32)
        return __shfl_sync(0xffffffff, sum, 0);

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    if (lane == 0)
        warp_sums[warp] = sum;
    __syncthreads();

    if (warp == 0)
    {
        sum = lane < block_size / 32 ? warp_sums[lane] : 0.f;
        sum = instancenorm_warp_sum(sum);
        if (lane == 0)
            warp_sums[0] = sum;
    }
    __syncthreads();

    return warp_sums[0];
}

template<int block_size, typename T>
__global__ void instancenorm_kernel(const T* input, T* output, size_t cstep, size_t out_cstep, int size, float eps,
                                    const float* gamma, const float* beta)
{
    __shared__ float mean_sums[block_size / 32];
    __shared__ float variance_sums[block_size / 32];

    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    const T* ptr = input + q * cstep;
    T* outptr = output + q * out_cstep;

    float sum = 0.f;
    for (int i = tid; i < size; i += block_size)
        sum += ptr[i];
    const float mean = instancenorm_block_sum<block_size>(sum, mean_sums) / size;

    float sqsum = 0.f;
    for (int i = tid; i < size; i += block_size)
    {
        const float diff = ptr[i] - mean;
        sqsum += diff * diff;
    }
    const float var = instancenorm_block_sum<block_size>(sqsum, variance_sums) / size;

    const float inv_stddev = rsqrtf(var + eps);
    const float a = gamma ? gamma[q] * inv_stddev : inv_stddev;
    const float b = gamma ? __fadd_rn(__fmul_rn(-mean, a), beta[q]) : -mean * a;

    for (int i = tid; i < size; i += block_size)
        outptr[i] = __fadd_rn(__fmul_rn(ptr[i], a), b);
}

int InstanceNorm_cuda::instancenorm_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
{
    if (!input_blob.gpu_data || input_blob.empty() || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        return -1;
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data || input_blob.c > channels))
        return -1;

    const float* input = static_cast<const float*>(input_blob.gpu_data);
    float* output = static_cast<float*>(output_blob.gpu_data);
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    const float* beta = affine ? static_cast<const float*>(beta_data_cuda.gpu_data) : 0;
    const int size = input_blob.w * input_blob.h * input_blob.d;
    const int channels = input_blob.c;
    const size_t cstep = input_blob.cstep;

    if (input_blob.elemsize == 2u && opt.use_bf16_storage)
        instancenorm_kernel<128><<<channels, 128>>>(static_cast<const InstanceNormStorage16<true>*>(input_blob.gpu_data), static_cast<InstanceNormStorage16<true>*>(output_blob.gpu_data), cstep, output_blob.cstep, size, eps, gamma, beta);
    else if (input_blob.elemsize == 2u)
        instancenorm_kernel<128><<<channels, 128>>>(static_cast<const InstanceNormStorage16<false>*>(input_blob.gpu_data), static_cast<InstanceNormStorage16<false>*>(output_blob.gpu_data), cstep, output_blob.cstep, size, eps, gamma, beta);
    else if (size <= 128)
        instancenorm_kernel<32><<<channels, 32>>>(input, output, cstep, output_blob.cstep, size, eps, gamma, beta);
    else if (size >= 8192)
    {
        // Large planes have enough work for a full block even with few channels.
        const int threads_per_block = 1024;
        instancenorm_kernel<threads_per_block><<<channels, threads_per_block>>>(input, output, cstep, output_blob.cstep, size, eps, gamma, beta);
    }
    else
        instancenorm_kernel<128><<<channels, 128>>>(input, output, cstep, output_blob.cstep, size, eps, gamma, beta);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA InstanceNorm %s failed  kernel launch failed  %s", &input_blob == &output_blob ? "inplace" : "forward", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
