// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "unaryop_cuda.h"

#if NCNN_CUDA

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

static int unaryop_launch_blocks(int work_items)
{
    return (work_items + 255) / 256;
}

template<int OpType>
static void unaryop_launch(const float* input, float* output, int size)
{
    const int blocks = unaryop_launch_blocks((size + 7) / 8);
    unaryop_fp32_kernel<OpType><<<blocks, 256>>>(input, output, size);
}

static int unaryop_cuda_launch(const float* input, float* output, int size, int op_type)
{
    switch (op_type)
    {
    case UnaryOp::Operation_ABS:
        unaryop_launch<UnaryOp::Operation_ABS>(input, output, size);
        break;
    case UnaryOp::Operation_NEG:
        unaryop_launch<UnaryOp::Operation_NEG>(input, output, size);
        break;
    case UnaryOp::Operation_FLOOR:
        unaryop_launch<UnaryOp::Operation_FLOOR>(input, output, size);
        break;
    case UnaryOp::Operation_CEIL:
        unaryop_launch<UnaryOp::Operation_CEIL>(input, output, size);
        break;
    case UnaryOp::Operation_SQUARE:
        unaryop_launch<UnaryOp::Operation_SQUARE>(input, output, size);
        break;
    case UnaryOp::Operation_SQRT:
        unaryop_launch<UnaryOp::Operation_SQRT>(input, output, size);
        break;
    case UnaryOp::Operation_RSQRT:
        unaryop_launch<UnaryOp::Operation_RSQRT>(input, output, size);
        break;
    case UnaryOp::Operation_EXP:
        unaryop_launch<UnaryOp::Operation_EXP>(input, output, size);
        break;
    case UnaryOp::Operation_LOG:
        unaryop_launch<UnaryOp::Operation_LOG>(input, output, size);
        break;
    case UnaryOp::Operation_SIN:
        unaryop_launch<UnaryOp::Operation_SIN>(input, output, size);
        break;
    case UnaryOp::Operation_COS:
        unaryop_launch<UnaryOp::Operation_COS>(input, output, size);
        break;
    case UnaryOp::Operation_TAN:
        unaryop_launch<UnaryOp::Operation_TAN>(input, output, size);
        break;
    case UnaryOp::Operation_ASIN:
        unaryop_launch<UnaryOp::Operation_ASIN>(input, output, size);
        break;
    case UnaryOp::Operation_ACOS:
        unaryop_launch<UnaryOp::Operation_ACOS>(input, output, size);
        break;
    case UnaryOp::Operation_ATAN:
        unaryop_launch<UnaryOp::Operation_ATAN>(input, output, size);
        break;
    case UnaryOp::Operation_RECIPROCAL:
        unaryop_launch<UnaryOp::Operation_RECIPROCAL>(input, output, size);
        break;
    case UnaryOp::Operation_TANH:
        unaryop_launch<UnaryOp::Operation_TANH>(input, output, size);
        break;
    case UnaryOp::Operation_LOG10:
        unaryop_launch<UnaryOp::Operation_LOG10>(input, output, size);
        break;
    case UnaryOp::Operation_ROUND:
        unaryop_launch<UnaryOp::Operation_ROUND>(input, output, size);
        break;
    case UnaryOp::Operation_TRUNC:
        unaryop_launch<UnaryOp::Operation_TRUNC>(input, output, size);
        break;
    case UnaryOp::Operation_SIGN:
        unaryop_launch<UnaryOp::Operation_SIGN>(input, output, size);
        break;
    case UnaryOp::Operation_EXPM1:
        unaryop_launch<UnaryOp::Operation_EXPM1>(input, output, size);
        break;
    case UnaryOp::Operation_SINH:
        unaryop_launch<UnaryOp::Operation_SINH>(input, output, size);
        break;
    case UnaryOp::Operation_ASINH:
        unaryop_launch<UnaryOp::Operation_ASINH>(input, output, size);
        break;
    case UnaryOp::Operation_COSH:
        unaryop_launch<UnaryOp::Operation_COSH>(input, output, size);
        break;
    case UnaryOp::Operation_ACOSH:
        unaryop_launch<UnaryOp::Operation_ACOSH>(input, output, size);
        break;
    case UnaryOp::Operation_ATANH:
        unaryop_launch<UnaryOp::Operation_ATANH>(input, output, size);
        break;
    case UnaryOp::Operation_LOG1P:
        unaryop_launch<UnaryOp::Operation_LOG1P>(input, output, size);
        break;
    default:
        return -100;
    }

    return unaryop_check_launch(input == output ? "inplace" : "forward");
}

int unaryop_cuda(const CudaMat& input_blob, CudaMat& output_blob, int op_type)
{
    if (input_blob.empty() || output_blob.empty() || !input_blob.gpu_data || !output_blob.gpu_data
        || input_blob.elemsize != sizeof(float) || output_blob.elemsize != sizeof(float))
        return -100;

    return unaryop_cuda_launch(
               static_cast<const float*>(input_blob.gpu_data),
               static_cast<float*>(output_blob.gpu_data),
               input_blob.total(),
               op_type);
}

int unaryop_cuda_inplace(CudaMat& input_blob, int op_type)
{
    if (input_blob.empty() || !input_blob.gpu_data || input_blob.elemsize != sizeof(float))
        return -100;

    float* data = static_cast<float*>(input_blob.gpu_data);
    return unaryop_cuda_launch(data, data, input_blob.total(), op_type);
}

} // namespace ncnn

#endif // NCNN_CUDA
