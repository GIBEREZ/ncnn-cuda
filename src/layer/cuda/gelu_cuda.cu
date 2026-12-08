// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gelu_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

static __device__ float gelu_gate(float x, bool fast)
{
    if (!fast)
        return 0.5f * erfcf(-0.70710678f * x);
    return 0.5f * (1.f + tanhf(0.79788452f * (x + 0.044715f * x * x * x)));
}
static __device__ float activate(float x, bool fast)
{
    return x * gelu_gate(x, fast);
}

static __global__ void gelu_fp32(const float4* input, float4* output, int count, bool fast)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float4 v = input[i];
    output[i] = make_float4(activate(v.x, fast), activate(v.y, fast), activate(v.z, fast), activate(v.w, fast));
}

template<bool bf16, bool half_math>
static __device__ unsigned short activate16(unsigned short bits, bool fast)
{
    float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    // Evaluate the nonlinear gate in FP32, including the negative tail.
    float gate = gelu_gate(x, fast);
    if (half_math)
        return __half_as_ushort(__hmul(__ushort_as_half(bits), __float2half_rn(gate)));
    float y = x * gate;
    if (bf16)
        return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
    return __half_as_ushort(__float2half_rn(y));
}

template<bool bf16, bool half_math>
static __global__ void gelu_16(const ushort4* input, ushort4* output, int count, bool fast)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    ushort4 v = input[i];
    output[i] = make_ushort4(activate16<bf16, half_math>(v.x, fast), activate16<bf16, half_math>(v.y, fast),
                             activate16<bf16, half_math>(v.z, fast), activate16<bf16, half_math>(v.w, fast));
}

int gelu_cuda(const CudaMat& input, CudaMat& output, bool fast_gelu, const Option& opt)
{
    if (input.empty() || !input.gpu_data || !output.gpu_data)
        return -100;
    // CudaMat aligns each channel to 16 bytes, including the last channel.
    const int count = input.total() / 4;
    const int blocks = (count + 255) / 256;
    if (input.elemsize == 4u)
        gelu_fp32<<<blocks, 256>>>((const float4*)input.gpu_data, (float4*)output.gpu_data, count, fast_gelu);
    else if (input.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))
    {
        const ushort4* src = (const ushort4*)input.gpu_data;
        ushort4* dst = (ushort4*)output.gpu_data;
        if (opt.use_bf16_storage)
            gelu_16<true, false><<<blocks, 256>>>(src, dst, count, fast_gelu);
        else if (opt.use_fp16_arithmetic)
            gelu_16<false, true><<<blocks, 256>>>(src, dst, count, fast_gelu);
        else
            gelu_16<false, false><<<blocks, 256>>>(src, dst, count, fast_gelu);
    }
    else
        return -100;
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace ncnn
#endif // NCNN_CUDA
