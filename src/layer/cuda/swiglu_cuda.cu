// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swiglu_cuda.h"

#if NCNN_CUDA

#include <float.h>

namespace ncnn {

static __device__ __forceinline__ float swiglu_scalar(float g, float u, float sigmoid_scale, float up_offset, float climit, float mlimit)
{
    g = g < climit ? g : climit;
    u = u < mlimit ? mlimit : u;
    u = u < climit ? u : climit;

    return __fdividef(g, 1.f + __expf(-sigmoid_scale * g)) * (u + up_offset);
}

static __device__ __forceinline__ float4 swiglu_float4(const float4& g, const float4& u, float sigmoid_scale, float up_offset, float climit, float mlimit)
{
    float4 out;
    out.x = swiglu_scalar(g.x, u.x, sigmoid_scale, up_offset, climit, mlimit);
    out.y = swiglu_scalar(g.y, u.y, sigmoid_scale, up_offset, climit, mlimit);
    out.z = swiglu_scalar(g.z, u.z, sigmoid_scale, up_offset, climit, mlimit);
    out.w = swiglu_scalar(g.w, u.w, sigmoid_scale, up_offset, climit, mlimit);
    return out;
}

static __global__ void swiglu_contiguous_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                float* __restrict__ output, int size,
                                                float sigmoid_scale, float up_offset, float climit, float mlimit)
{
    const int vector_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = vector_index * 4;

    if (index + 3 < size)
    {
        const float4 g = *reinterpret_cast<const float4*>(gate + index);
        const float4 u = *reinterpret_cast<const float4*>(up + index);
        *reinterpret_cast<float4*>(output + index) = swiglu_float4(g, u, sigmoid_scale, up_offset, climit, mlimit);
        return;
    }

    for (int i = 0; i < 4 && index + i < size; i++)
    {
        const int tail_index = index + i;
        output[tail_index] = swiglu_scalar(gate[tail_index], up[tail_index], sigmoid_scale, up_offset, climit, mlimit);
    }
}

static __global__ void swiglu_channel_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                             float* __restrict__ output, int channel_size, size_t cstep,
                                             float sigmoid_scale, float up_offset, float climit, float mlimit)
{
    const int vector_index = blockIdx.x * blockDim.x + threadIdx.x;
    const int index = vector_index * 4;
    const size_t channel_offset = (size_t)blockIdx.y * cstep;

    if (index + 3 < channel_size)
    {
        const float4 g = *reinterpret_cast<const float4*>(gate + channel_offset + index);
        const float4 u = *reinterpret_cast<const float4*>(up + channel_offset + index);
        *reinterpret_cast<float4*>(output + channel_offset + index) = swiglu_float4(g, u, sigmoid_scale, up_offset, climit, mlimit);
        return;
    }

    for (int i = 0; i < 4 && index + i < channel_size; i++)
    {
        const size_t tail_index = channel_offset + index + i;
        output[tail_index] = swiglu_scalar(gate[tail_index], up[tail_index], sigmoid_scale, up_offset, climit, mlimit);
    }
}

int swiglu_cuda(const CudaMat& gate, const CudaMat& up, CudaMat& output_blob, float sigmoid_scale, float up_offset, float activation_limit)
{
    const int channel_size = gate.w * gate.h * gate.d;
    if (channel_size <= 0 || gate.c <= 0 || gate.cstep < (size_t)channel_size)
        return -1;

    const float climit = activation_limit > 0.f ? activation_limit : FLT_MAX;
    const float mlimit = -climit;
    const float* gate_ptr = static_cast<const float*>(gate.gpu_data);
    const float* up_ptr = static_cast<const float*>(up.gpu_data);
    float* output_ptr = static_cast<float*>(output_blob.gpu_data);

    const int block_size = 256;
    const int vectors_per_channel = (channel_size + 3) / 4;

    if (gate.c == 1)
    {
        const int grid_size = (vectors_per_channel + block_size - 1) / block_size;
        swiglu_contiguous_kernel<<<grid_size, block_size>>>(gate_ptr, up_ptr, output_ptr, channel_size,
                                                             sigmoid_scale, up_offset, climit, mlimit);
    }
    else if (gate.cstep == (size_t)channel_size)
    {
        const int total_size = channel_size * gate.c;
        const int vector_count = (total_size + 3) / 4;
        const int grid_size = (vector_count + block_size - 1) / block_size;
        swiglu_contiguous_kernel<<<grid_size, block_size>>>(gate_ptr, up_ptr, output_ptr, total_size,
                                                             sigmoid_scale, up_offset, climit, mlimit);
    }
    else
    {
        const dim3 grid((vectors_per_channel + block_size - 1) / block_size, gate.c);
        swiglu_channel_kernel<<<grid, block_size>>>(gate_ptr, up_ptr, output_ptr, channel_size, gate.cstep,
                                                     sigmoid_scale, up_offset, climit, mlimit);
    }

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA SwiGLU forward failed  kernel launch error %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn

#endif // NCNN_CUDA
