// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gelu_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

static int gelu_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA GELU %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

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

static __global__ void gelu_fp32_kernel(const float4* input_blob, float4* output_blob, int count, bool fast)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float4 v = input_blob[i];
    output_blob[i] = make_float4(activate(v.x, fast), activate(v.y, fast), activate(v.z, fast), activate(v.w, fast));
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
static __global__ void gelu_16_kernel(const ushort4* input_blob, ushort4* output_blob, int count, bool fast)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    ushort4 v = input_blob[i];
    output_blob[i] = make_ushort4(activate16<bf16, half_math>(v.x, fast), activate16<bf16, half_math>(v.y, fast),
                             activate16<bf16, half_math>(v.z, fast), activate16<bf16, half_math>(v.w, fast));
}

int gelu_cuda(const CudaMat& input_blob, CudaMat& output_blob, bool fast_gelu, const Option& opt)
{
    if (input_blob.empty() || !input_blob.gpu_data || !output_blob.gpu_data)
        return -100;
    // CudaMat aligns each channel to 16 bytes, including the last channel.
    const int count = input_blob.total() / 4;
    const int blocks = (count + 255) / 256;
    if (input_blob.elemsize == 4u)
        gelu_fp32_kernel<<<blocks, 256>>>((const float4*)input_blob.gpu_data, (float4*)output_blob.gpu_data, count, fast_gelu);
    else if (input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))
    {
        const ushort4* src = (const ushort4*)input_blob.gpu_data;
        ushort4* dst = (ushort4*)output_blob.gpu_data;
        if (opt.use_bf16_storage)
            gelu_16_kernel<true, false><<<blocks, 256>>>(src, dst, count, fast_gelu);
        else if (opt.use_fp16_arithmetic)
            gelu_16_kernel<false, true><<<blocks, 256>>>(src, dst, count, fast_gelu);
        else
            gelu_16_kernel<false, false><<<blocks, 256>>>(src, dst, count, fast_gelu);
    }
    else
        return -100;
    return gelu_check_launch(input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
}

} // namespace ncnn
#endif // NCNN_CUDA
