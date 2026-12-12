// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swish_cuda.h"

#if NCNN_CUDA
#include <cuda_fp16.h>

namespace ncnn {

static int swish_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Swish %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

static __device__ float swish_gate(float x)
{
    return __frcp_rn(1.f + __expf(-x));
}
static __device__ float activate(float x)
{
    return __fdividef(x, 1.f + __expf(-x));
}

static __global__ void swish_fp32_kernel(const float4* input_blob, float4* output_blob, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    float4 v = input_blob[i];
    output_blob[i] = make_float4(activate(v.x), activate(v.y), activate(v.z), activate(v.w));
}

template<bool bf16, bool half_math>
static __device__ unsigned short activate16(unsigned short bits)
{
    float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    // Evaluate the nonlinear gate in FP32, including the negative tail.
    float gate = swish_gate(x);
    if (half_math)
        return __half_as_ushort(__hmul(__ushort_as_half(bits), __float2half_rn(gate)));
    float y = x * gate;
    if (bf16)
        return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
    return __half_as_ushort(__float2half_rn(y));
}

template<bool bf16, bool half_math>
static __global__ void swish_16_kernel(const ushort4* input_blob, ushort4* output_blob, int count)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    ushort4 v = input_blob[i];
    output_blob[i] = make_ushort4(activate16<bf16, half_math>(v.x), activate16<bf16, half_math>(v.y),
                             activate16<bf16, half_math>(v.z), activate16<bf16, half_math>(v.w));
}

int swish_cuda(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt)
{
    if (input_blob.empty() || !input_blob.gpu_data || !output_blob.gpu_data)
        return -100;
    // CudaMat aligns each channel to 16 bytes, including the last channel.
    const int count = input_blob.total() / 4;
    const int blocks = (count + 255) / 256;
    if (input_blob.elemsize == 4u)
        swish_fp32_kernel<<<blocks, count <= 32 ? 32 : 256>>>((const float4*)input_blob.gpu_data, (float4*)output_blob.gpu_data, count);
    else if (input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))
    {
        const ushort4* src = (const ushort4*)input_blob.gpu_data;
        ushort4* dst = (ushort4*)output_blob.gpu_data;
        if (opt.use_bf16_storage)
            swish_16_kernel<true, false><<<blocks, 256>>>(src, dst, count);
        else if (opt.use_fp16_arithmetic)
            swish_16_kernel<false, true><<<blocks, 256>>>(src, dst, count);
        else
            swish_16_kernel<false, false><<<blocks, 256>>>(src, dst, count);
    }
    else
        return -100;
    return swish_check_launch(input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
}

} // namespace ncnn
#endif // NCNN_CUDA
