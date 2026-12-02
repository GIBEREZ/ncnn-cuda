// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_cuda.h"

namespace ncnn {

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

template<int block_size>
__global__ void instancenorm_kernel(const float* input, float* output, size_t cstep, int size, float eps,
                                    const float* gamma, const float* beta)
{
    __shared__ float mean_sums[block_size / 32];
    __shared__ float variance_sums[block_size / 32];

    const int q = blockIdx.x;
    const int tid = threadIdx.x;
    const float* ptr = input + q * cstep;
    float* outptr = output + q * cstep;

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

int InstanceNorm_cuda::forward_cuda(const CudaMat& bottom_blob, CudaMat& top_blob) const
{
    if (!bottom_blob.gpu_data || bottom_blob.empty() || bottom_blob.elemsize != sizeof(float))
        return -1;
    if (affine && (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data || bottom_blob.c > channels))
        return -1;

    const float* input = static_cast<const float*>(bottom_blob.gpu_data);
    float* output = static_cast<float*>(top_blob.gpu_data);
    const float* gamma = affine ? static_cast<const float*>(gamma_data_cuda.gpu_data) : 0;
    const float* beta = affine ? static_cast<const float*>(beta_data_cuda.gpu_data) : 0;
    const int size = bottom_blob.w * bottom_blob.h * bottom_blob.d;
    const int channels = bottom_blob.c;
    const size_t cstep = bottom_blob.cstep;

    if (size <= 128)
        instancenorm_kernel<32><<<channels, 32>>>(input, output, cstep, size, eps, gamma, beta);
    else
        instancenorm_kernel<128><<<channels, 128>>>(input, output, cstep, size, eps, gamma, beta);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int InstanceNorm_cuda::forward_inplace(CudaMat& bottom_top_blob, const Option& /*opt*/) const
{
    return forward_cuda(bottom_top_blob, bottom_top_blob);
}

} // namespace ncnn
