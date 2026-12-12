// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "unaryop_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace ncnn {

static int unaryop_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA UnaryOp %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

template<int OpType>
__device__ __forceinline__ float unaryop_apply(float x)
{
    if (OpType == UnaryOp::Operation_ABS)
        return fabsf(x);
    if (OpType == UnaryOp::Operation_NEG)
        return -x;
    if (OpType == UnaryOp::Operation_FLOOR)
        return floorf(x);
    if (OpType == UnaryOp::Operation_CEIL)
        return ceilf(x);
    if (OpType == UnaryOp::Operation_SQUARE)
        return x * x;
    if (OpType == UnaryOp::Operation_SQRT)
        return sqrtf(x);
    if (OpType == UnaryOp::Operation_RSQRT)
        return 1.0f / sqrtf(x);
    if (OpType == UnaryOp::Operation_EXP)
        return expf(x);
    if (OpType == UnaryOp::Operation_LOG)
        return logf(x);
    if (OpType == UnaryOp::Operation_SIN)
        return sinf(x);
    if (OpType == UnaryOp::Operation_COS)
        return cosf(x);
    if (OpType == UnaryOp::Operation_TAN)
        return tanf(x);
    if (OpType == UnaryOp::Operation_ASIN)
        return asinf(x);
    if (OpType == UnaryOp::Operation_ACOS)
        return acosf(x);
    if (OpType == UnaryOp::Operation_ATAN)
        return atanf(x);
    if (OpType == UnaryOp::Operation_RECIPROCAL)
        return 1.0f / x;
    if (OpType == UnaryOp::Operation_TANH)
        return tanhf(x);
    if (OpType == UnaryOp::Operation_LOG10)
        return log10f(x);
    if (OpType == UnaryOp::Operation_ROUND)
        return rintf(x);
    if (OpType == UnaryOp::Operation_TRUNC)
        return truncf(x);
    if (OpType == UnaryOp::Operation_SIGN)
        return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f;
    if (OpType == UnaryOp::Operation_EXPM1)
        return expm1f(x);
    if (OpType == UnaryOp::Operation_SINH)
        return sinhf(x);
    if (OpType == UnaryOp::Operation_ASINH)
        return asinhf(x);
    if (OpType == UnaryOp::Operation_COSH)
        return coshf(x);
    if (OpType == UnaryOp::Operation_ACOSH)
        return acoshf(x);
    if (OpType == UnaryOp::Operation_ATANH)
        return atanhf(x);
    if (OpType == UnaryOp::Operation_LOG1P)
        return log1pf(x);

    return x;
}

template<int OpType>
__global__ void unaryop_fp32_kernel(const float* input, float* output, int size)
{
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (index + 7 < size)
    {
        const float4 v0 = *reinterpret_cast<const float4*>(input + index);
        const float4 v1 = *reinterpret_cast<const float4*>(input + index + 4);
        float4 result0;
        float4 result1;
        result0.x = unaryop_apply<OpType>(v0.x);
        result0.y = unaryop_apply<OpType>(v0.y);
        result0.z = unaryop_apply<OpType>(v0.z);
        result0.w = unaryop_apply<OpType>(v0.w);
        result1.x = unaryop_apply<OpType>(v1.x);
        result1.y = unaryop_apply<OpType>(v1.y);
        result1.z = unaryop_apply<OpType>(v1.z);
        result1.w = unaryop_apply<OpType>(v1.w);
        *reinterpret_cast<float4*>(output + index) = result0;
        *reinterpret_cast<float4*>(output + index + 4) = result1;
    }
    else if (index + 3 < size)
    {
        const float4 v = *reinterpret_cast<const float4*>(input + index);
        float4 result;
        result.x = unaryop_apply<OpType>(v.x);
        result.y = unaryop_apply<OpType>(v.y);
        result.z = unaryop_apply<OpType>(v.z);
        result.w = unaryop_apply<OpType>(v.w);
        *reinterpret_cast<float4*>(output + index) = result;
    }
    else
    {
        for (int i = index; i < size; i++)
        {
            output[i] = unaryop_apply<OpType>(input[i]);
        }
    }
}

template<int OpType, bool bf16>
static __global__ void unaryop_16_kernel(const unsigned short* input, unsigned short* output, int count, int channel_size,
                                        int input_padding, int output_padding)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const int q = input_padding || output_padding ? i / channel_size : 0;
    const unsigned short bits = input[i + q * input_padding];
    const float x = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(__ushort_as_half(bits));
    const float y = unaryop_apply<OpType>(x);
    output[i + q * output_padding] = bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16)
                                         : __half_as_ushort(__float2half_rn(y));
}

template<int OpType>
static void unaryop_launch(const CudaMat& input, CudaMat& output, bool bf16)
{
    const int threads_per_block = 256;
    if (input.elemsize == sizeof(float))
    {
        const int size = input.total();
        const int blocks_per_grid = 1 + (size - 1) / (threads_per_block * 8);
        unaryop_fp32_kernel<OpType><<<blocks_per_grid, threads_per_block>>>(
            static_cast<const float*>(input.gpu_data), static_cast<float*>(output.gpu_data), size);
        return;
    }

    const int channel_size = input.w * input.h * input.d;
    const int count = channel_size * input.c;
    const int input_padding = (int)input.cstep - channel_size;
    const int output_padding = (int)output.cstep - channel_size;
    const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
    const unsigned short* src = static_cast<const unsigned short*>(input.gpu_data);
    unsigned short* dst = static_cast<unsigned short*>(output.gpu_data);
    if (bf16)
        unaryop_16_kernel<OpType, true><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding);
    else
        unaryop_16_kernel<OpType, false><<<blocks_per_grid, threads_per_block>>>(src, dst, count, channel_size, input_padding, output_padding);
}

int unaryop_cuda(const CudaMat& input_blob, CudaMat& output_blob, int op_type, const Option& opt)
{
    if (input_blob.empty() || output_blob.empty() || !input_blob.gpu_data || !output_blob.gpu_data
        || output_blob.elemsize != input_blob.elemsize
        || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        return -100;

    const bool bf16 = opt.use_bf16_storage;
    switch (op_type)
    {
    case UnaryOp::Operation_ABS:
        unaryop_launch<UnaryOp::Operation_ABS>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_NEG:
        unaryop_launch<UnaryOp::Operation_NEG>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_FLOOR:
        unaryop_launch<UnaryOp::Operation_FLOOR>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_CEIL:
        unaryop_launch<UnaryOp::Operation_CEIL>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_SQUARE:
        unaryop_launch<UnaryOp::Operation_SQUARE>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_SQRT:
        unaryop_launch<UnaryOp::Operation_SQRT>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_RSQRT:
        unaryop_launch<UnaryOp::Operation_RSQRT>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_EXP:
        unaryop_launch<UnaryOp::Operation_EXP>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_LOG:
        unaryop_launch<UnaryOp::Operation_LOG>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_SIN:
        unaryop_launch<UnaryOp::Operation_SIN>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_COS:
        unaryop_launch<UnaryOp::Operation_COS>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_TAN:
        unaryop_launch<UnaryOp::Operation_TAN>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_ASIN:
        unaryop_launch<UnaryOp::Operation_ASIN>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_ACOS:
        unaryop_launch<UnaryOp::Operation_ACOS>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_ATAN:
        unaryop_launch<UnaryOp::Operation_ATAN>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_RECIPROCAL:
        unaryop_launch<UnaryOp::Operation_RECIPROCAL>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_TANH:
        unaryop_launch<UnaryOp::Operation_TANH>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_LOG10:
        unaryop_launch<UnaryOp::Operation_LOG10>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_ROUND:
        unaryop_launch<UnaryOp::Operation_ROUND>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_TRUNC:
        unaryop_launch<UnaryOp::Operation_TRUNC>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_SIGN:
        unaryop_launch<UnaryOp::Operation_SIGN>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_EXPM1:
        unaryop_launch<UnaryOp::Operation_EXPM1>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_SINH:
        unaryop_launch<UnaryOp::Operation_SINH>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_ASINH:
        unaryop_launch<UnaryOp::Operation_ASINH>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_COSH:
        unaryop_launch<UnaryOp::Operation_COSH>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_ACOSH:
        unaryop_launch<UnaryOp::Operation_ACOSH>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_ATANH:
        unaryop_launch<UnaryOp::Operation_ATANH>(input_blob, output_blob, bf16);
        break;
    case UnaryOp::Operation_LOG1P:
        unaryop_launch<UnaryOp::Operation_LOG1P>(input_blob, output_blob, bf16);
        break;
    default:
        return -100;
    }

    return unaryop_check_launch(input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
}

int unaryop_cuda_inplace(CudaMat& input_blob, int op_type, const Option& opt)
{
    return unaryop_cuda(input_blob, input_blob, op_type, opt);
}

} // namespace ncnn

#endif // NCNN_CUDA
