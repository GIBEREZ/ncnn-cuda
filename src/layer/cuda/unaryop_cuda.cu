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

static __device__ __forceinline__ float unaryop_apply(float x, int op_type)
{
    switch (op_type)
    {
    case UnaryOp::Operation_ABS: return fabsf(x);
    case UnaryOp::Operation_NEG: return -x;
    case UnaryOp::Operation_FLOOR: return floorf(x);
    case UnaryOp::Operation_CEIL: return ceilf(x);
    case UnaryOp::Operation_SQUARE: return x * x;
    case UnaryOp::Operation_SQRT: return sqrtf(x);
    case UnaryOp::Operation_RSQRT: return 1.0f / sqrtf(x);
    case UnaryOp::Operation_EXP: return expf(x);
    case UnaryOp::Operation_LOG: return logf(x);
    case UnaryOp::Operation_SIN: return sinf(x);
    case UnaryOp::Operation_COS: return cosf(x);
    case UnaryOp::Operation_TAN: return tanf(x);
    case UnaryOp::Operation_ASIN: return asinf(x);
    case UnaryOp::Operation_ACOS: return acosf(x);
    case UnaryOp::Operation_ATAN: return atanf(x);
    case UnaryOp::Operation_RECIPROCAL: return 1.0f / x;
    case UnaryOp::Operation_TANH: return tanhf(x);
    case UnaryOp::Operation_LOG10: return log10f(x);
    case UnaryOp::Operation_ROUND: return rintf(x);
    case UnaryOp::Operation_TRUNC: return truncf(x);
    case UnaryOp::Operation_SIGN: return x > 0.0f ? 1.0f : x < 0.0f ? -1.0f : 0.0f;
    case UnaryOp::Operation_EXPM1: return expm1f(x);
    case UnaryOp::Operation_SINH: return sinhf(x);
    case UnaryOp::Operation_ASINH: return asinhf(x);
    case UnaryOp::Operation_COSH: return coshf(x);
    case UnaryOp::Operation_ACOSH: return acoshf(x);
    case UnaryOp::Operation_ATANH: return atanhf(x);
    case UnaryOp::Operation_LOG1P: return log1pf(x);
    default: return x;
    }
}

static __device__ __forceinline__ __half unaryop_apply(__half x, int op_type)
{
    return __float2half_rn(unaryop_apply(__half2float(x), op_type));
}

static __device__ __forceinline__ unsigned short unaryop_apply(unsigned short x, int op_type)
{
    const float y = unaryop_apply(__uint_as_float((unsigned int)x << 16), op_type);
    // Match ncnn::float32_to_bfloat16, including halfway values.
    return (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16);
}

template<typename T, int Lanes>
struct alignas(sizeof(T) * Lanes) UnaryOpPack
{
    T values[Lanes];
};

template<int OpType, typename T, int Lanes>
static __global__ void unaryop_kernel(const UnaryOpPack<T, Lanes>* input, UnaryOpPack<T, Lanes>* output, int count)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    UnaryOpPack<T, Lanes> v = input[i];
    #pragma unroll
    for (int j = 0; j < Lanes; ++j)
        v.values[j] = unaryop_apply(v.values[j], OpType);
    output[i] = v;
}

// Share one fallback per storage type. Views need not start at a vector
// boundary and the gaps on either side may belong to another tensor.
template<typename T>
static __global__ void unaryop_strided_kernel(const T* input, T* output, int count, int channel_size,
                                             size_t input_padding, size_t output_padding, int op_type)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const int q = channel_size == 1 ? i : i / channel_size;
    output[i + q * output_padding] = unaryop_apply(input[i + q * input_padding], op_type);
}

template<int OpType, typename T>
static void unaryop_launch_typed(const CudaMat& input, CudaMat& output, cudaStream_t stream)
{
    const int threads_per_block = 128;
    const int channel_size = input.w * input.h * input.d;
    // Full CudaMats own their aligned channel padding. Skip even owned
    // padding when a tiny plane would spend most of its work on gaps.
    if (input.refcount && output.refcount && input.cstep == output.cstep && input.cstep <= (size_t)channel_size * 2)
    {
        // Keep expensive math to four independent values per thread.
        constexpr bool simple = OpType <= UnaryOp::Operation_SQUARE || (OpType >= UnaryOp::Operation_ROUND && OpType <= UnaryOp::Operation_SIGN);
        constexpr int lanes = simple ? 16 / sizeof(T) : 4;
        using Pack = UnaryOpPack<T, lanes>;
        const int count = input.total() / lanes;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        unaryop_kernel<OpType><<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const Pack*>(input.gpu_data), static_cast<Pack*>(output.gpu_data), count);
    }
    else
    {
        const int count = channel_size * input.c;
        const int blocks_per_grid = 1 + (count - 1) / threads_per_block;
        unaryop_strided_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(static_cast<const T*>(input.gpu_data), static_cast<T*>(output.gpu_data),
                                                                      count, channel_size, input.cstep - channel_size, output.cstep - channel_size, OpType);
    }
}

template<int OpType>
static void unaryop_launch(const CudaMat& input, CudaMat& output, bool bf16, cudaStream_t stream)
{
    if (input.elemsize == sizeof(float))
        unaryop_launch_typed<OpType, float>(input, output, stream);
    else if (bf16)
        unaryop_launch_typed<OpType, unsigned short>(input, output, stream);
    else
        unaryop_launch_typed<OpType, __half>(input, output, stream);
}

int unaryop_cuda(const CudaMat& input_blob, CudaMat& output_blob, int op_type, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA UnaryOp %s failed  get_stream returned %d", input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward", ret);
        return ret;
    }

    if (input_blob.empty() || output_blob.empty() || !input_blob.gpu_data || !output_blob.gpu_data
        || output_blob.elemsize != input_blob.elemsize
        || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        return -100;

    const bool bf16 = opt.use_bf16_storage;
    switch (op_type)
    {
    case UnaryOp::Operation_ABS:
        unaryop_launch<UnaryOp::Operation_ABS>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_NEG:
        unaryop_launch<UnaryOp::Operation_NEG>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_FLOOR:
        unaryop_launch<UnaryOp::Operation_FLOOR>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_CEIL:
        unaryop_launch<UnaryOp::Operation_CEIL>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_SQUARE:
        unaryop_launch<UnaryOp::Operation_SQUARE>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_SQRT:
        unaryop_launch<UnaryOp::Operation_SQRT>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_RSQRT:
        unaryop_launch<UnaryOp::Operation_RSQRT>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_EXP:
        unaryop_launch<UnaryOp::Operation_EXP>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_LOG:
        unaryop_launch<UnaryOp::Operation_LOG>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_SIN:
        unaryop_launch<UnaryOp::Operation_SIN>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_COS:
        unaryop_launch<UnaryOp::Operation_COS>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_TAN:
        unaryop_launch<UnaryOp::Operation_TAN>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_ASIN:
        unaryop_launch<UnaryOp::Operation_ASIN>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_ACOS:
        unaryop_launch<UnaryOp::Operation_ACOS>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_ATAN:
        unaryop_launch<UnaryOp::Operation_ATAN>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_RECIPROCAL:
        unaryop_launch<UnaryOp::Operation_RECIPROCAL>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_TANH:
        unaryop_launch<UnaryOp::Operation_TANH>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_LOG10:
        unaryop_launch<UnaryOp::Operation_LOG10>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_ROUND:
        unaryop_launch<UnaryOp::Operation_ROUND>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_TRUNC:
        unaryop_launch<UnaryOp::Operation_TRUNC>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_SIGN:
        unaryop_launch<UnaryOp::Operation_SIGN>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_EXPM1:
        unaryop_launch<UnaryOp::Operation_EXPM1>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_SINH:
        unaryop_launch<UnaryOp::Operation_SINH>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_ASINH:
        unaryop_launch<UnaryOp::Operation_ASINH>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_COSH:
        unaryop_launch<UnaryOp::Operation_COSH>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_ACOSH:
        unaryop_launch<UnaryOp::Operation_ACOSH>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_ATANH:
        unaryop_launch<UnaryOp::Operation_ATANH>(input_blob, output_blob, bf16, stream);
        break;
    case UnaryOp::Operation_LOG1P:
        unaryop_launch<UnaryOp::Operation_LOG1P>(input_blob, output_blob, bf16, stream);
        break;
    default:
        return -100;
    }

    return unaryop_check_launch(input_blob.gpu_data == output_blob.gpu_data ? "inplace" : "forward");
}

int unaryop_cuda_inplace(CudaMat& input_blob, int op_type, CudaCompute& cmd, const Option& opt)
{
    return unaryop_cuda(input_blob, input_blob, op_type, cmd, opt);
}

} // namespace ncnn

#endif // NCNN_CUDA
