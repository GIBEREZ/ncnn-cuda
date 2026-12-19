// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "eltwise_cuda.h"

#if NCNN_CUDA

#include <cuda_fp16.h>

#include <cuda_runtime.h>

#include <climits>

namespace ncnn {

// Storage only. Match NCNN BF16 rounding, including halfway values.
template<bool bf16>
struct EltwiseStorage16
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

static int eltwise_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Eltwise forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -2;
    }
    return 0;
}

namespace {

const int eltwise_cuda_max_chunk_inputs = 8;

template<typename T>
struct EltwiseParam
{
    const T* inputs[eltwise_cuda_max_chunk_inputs];
    float coeffs[eltwise_cuda_max_chunk_inputs];
    int count;
    int accumulate;
};

__device__ __forceinline__ float eltwise_sum_scalar(float value, float input, float coeff)
{
    return __fadd_rn(value, __fmul_rn(input, coeff));
}

__device__ __forceinline__ float4 eltwise_sum_vector(float4 value, float4 input, float coeff)
{
    value.x = eltwise_sum_scalar(value.x, input.x, coeff);
    value.y = eltwise_sum_scalar(value.y, input.y, coeff);
    value.z = eltwise_sum_scalar(value.z, input.z, coeff);
    value.w = eltwise_sum_scalar(value.w, input.w, coeff);
    return value;
}

__device__ __forceinline__ float eltwise_max_scalar(float value, float input)
{
    return value < input ? input : value;
}

__device__ __forceinline__ float4 eltwise_max_vector(float4 value, float4 input)
{
    value.x = eltwise_max_scalar(value.x, input.x);
    value.y = eltwise_max_scalar(value.y, input.y);
    value.z = eltwise_max_scalar(value.z, input.z);
    value.w = eltwise_max_scalar(value.w, input.w);
    return value;
}

template<int OperationType>
__global__ void eltwise_scalar_kernel(EltwiseParam<float> param, float* output, int count, int plane, int cstep)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const unsigned int offset = cstep == plane ? i : i + (i / plane) * (cstep - plane);

    float value;
    int input_index;

    if (param.accumulate)
    {
        value = output[offset];
        input_index = 0;
    }
    else
    {
        value = param.inputs[0][offset];
        if (OperationType == 1)
            value = __fmul_rn(value, param.coeffs[0]);
        input_index = 1;
    }

    for (; input_index < param.count; input_index++)
    {
        const float input = param.inputs[input_index][offset];
        if (OperationType == 0)
            value = __fmul_rn(value, input);
        else if (OperationType == 1)
            value = eltwise_sum_scalar(value, input, param.coeffs[input_index]);
        else
            value = eltwise_max_scalar(value, input);
    }

    output[offset] = value;
}

template<int OperationType>
__global__ void eltwise_vector_kernel(EltwiseParam<float> param, float4* output, int count, int plane, int cstep)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const unsigned int offset = cstep == plane ? i : i + (i / plane) * (cstep - plane);

    float4 value;
    int input_index;

    if (param.accumulate)
    {
        value = output[offset];
        input_index = 0;
    }
    else
    {
        value = reinterpret_cast<const float4*>(param.inputs[0])[offset];
        if (OperationType == 1)
        {
            const float coeff = param.coeffs[0];
            value.x = __fmul_rn(value.x, coeff);
            value.y = __fmul_rn(value.y, coeff);
            value.z = __fmul_rn(value.z, coeff);
            value.w = __fmul_rn(value.w, coeff);
        }
        input_index = 1;
    }

    for (; input_index < param.count; input_index++)
    {
        const float4 input = reinterpret_cast<const float4*>(param.inputs[input_index])[offset];
        if (OperationType == 0)
        {
            value.x = __fmul_rn(value.x, input.x);
            value.y = __fmul_rn(value.y, input.y);
            value.z = __fmul_rn(value.z, input.z);
            value.w = __fmul_rn(value.w, input.w);
        }
        else if (OperationType == 1)
        {
            value = eltwise_sum_vector(value, input, param.coeffs[input_index]);
        }
        else
        {
            value = eltwise_max_vector(value, input);
        }
    }

    output[offset] = value;
}

// The two-input, unweighted SUM is the residual connection in ResNet.
template<typename T>
struct alignas(16) EltwiseSum2Pack
{
    static constexpr int lanes = 16 / sizeof(T);
    T values[lanes];
};

template<typename T>
__global__ void eltwise_sum2_dense_kernel(const EltwiseSum2Pack<T>* a, const EltwiseSum2Pack<T>* b,
                                          EltwiseSum2Pack<T>* output, int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const EltwiseSum2Pack<T> x = a[i];
    const EltwiseSum2Pack<T> y = b[i];
    EltwiseSum2Pack<T> result;
    // EltwiseStorage16 widens before the add and rounds only on assignment.
    #pragma unroll
    for (int j = 0; j < EltwiseSum2Pack<T>::lanes; j++)
        result.values[j] = x.values[j] + y.values[j];

    output[i] = result;
}

template<typename T>
__global__ void eltwise_sum2_strided_kernel(const T* a, const T* b, T* output, int count, int plane,
                                    size_t a_stride, size_t b_stride, size_t output_stride)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const unsigned int q = i / plane;
    const unsigned int inner = i - q * plane;
    output[q * output_stride + inner] = a[q * a_stride + inner] + b[q * b_stride + inner];
}

template<typename T>
int launch_sum2(const CudaMat& a, const CudaMat& b, CudaMat& output, int plane)
{
    using Pack = EltwiseSum2Pack<T>;
    // Equal, owned layouts allow one linear pass across channel padding.
    // A borrowed or shortened view may end before the final padding bytes.
    const size_t channel_bytes = alignSize((size_t)plane * sizeof(T), sizeof(Pack));
    const size_t stride = channel_bytes / sizeof(T);
    const size_t bytes = channel_bytes * output.c;
    if (a.refcount && b.refcount && output.refcount
        && a.cstep == stride && b.cstep == stride && output.cstep == stride
        && a.alloc_bytes >= bytes && b.alloc_bytes >= bytes && output.alloc_bytes >= bytes
        && (stride == plane || NCNN_XADD(output.refcount, 0) == 1))
    {
        const int vectors = (int)(bytes / sizeof(Pack));
        const int threads_per_block = 128;
        const int blocks_per_grid = (vectors - 1) / threads_per_block + 1;
        eltwise_sum2_dense_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<const Pack*>(a.gpu_data), static_cast<const Pack*>(b.gpu_data),
            static_cast<Pack*>(output.gpu_data), vectors);
    }
    else
    {
        const int count = plane * a.c;
        const int threads_per_block = sizeof(T) == 4 ? 128 : 256;
        const int blocks_per_grid = (count - 1) / threads_per_block + 1;
        eltwise_sum2_strided_kernel<<<blocks_per_grid, threads_per_block>>>(
            static_cast<const T*>(a.gpu_data), static_cast<const T*>(b.gpu_data),
            static_cast<T*>(output.gpu_data), count, plane, a.cstep, b.cstep, output.cstep);
    }
    return eltwise_check_launch();
}

bool output_matches(const CudaMat& output_blob, const CudaMat& reference)
{
    return !output_blob.empty()
           && output_blob.dims == reference.dims
           && output_blob.w == reference.w
           && output_blob.h == reference.h
           && output_blob.d == reference.d
           && output_blob.c == reference.c
           && output_blob.elemsize == reference.elemsize
           && (reference.c == 1 || output_blob.cstep == reference.cstep)
           && output_blob.gpu_data != 0;
}

bool output_aliases_input(const CudaMat& output_blob, const std::vector<CudaMat>& input_blobs)
{
    for (size_t i = 0; i < input_blobs.size(); i++)
    {
        if (output_blob.gpu_data == input_blobs[i].gpu_data)
            return true;
    }
    return false;
}

bool ensure_output(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, CudaAllocator* allocator)
{
    if (output_matches(output_blob, input_blobs[0]) && output_blob.allocator == allocator
            && !output_aliases_input(output_blob, input_blobs))
        return true;

    CudaMat output;
    output.create_like(input_blobs[0], allocator);
    if (output.empty())
        return false;

    output_blob = output;
    return true;
}

template<typename T>
void fill_chunk_param(const std::vector<CudaMat>& input_blobs, const Mat& coeffs, int begin, int end, bool accumulate, EltwiseParam<T>& param)
{
    param.count = end - begin;
    param.accumulate = accumulate ? 1 : 0;

    for (int i = 0; i < param.count; i++)
    {
        const int input_index = begin + i;
        param.inputs[i] = static_cast<const T*>(input_blobs[input_index].gpu_data);
        param.coeffs[i] = coeffs.w == 0 ? 1.f : coeffs[input_index];
    }
}

template<int OperationType>
void launch_eltwise(EltwiseParam<float> param, float* output, int plane, int channels, size_t output_cstep, bool use_vector)
{
    const int threads = 256;
    const int cstep = (int)output_cstep;

    if (use_vector)
    {
        const int plane_vectors = plane / 4;
        const unsigned int count = (unsigned int)plane_vectors * channels;
        eltwise_vector_kernel<OperationType><<<(count + threads - 1) / threads, threads>>>(
            param, reinterpret_cast<float4*>(output), count, plane_vectors, cstep / 4);
    }
    else
    {
        const unsigned int count = (unsigned int)plane * channels;
        eltwise_scalar_kernel<OperationType><<<(count + threads - 1) / threads, threads>>>(param, output, count, plane, cstep);
    }
}

int launch_eltwise_chunks(const std::vector<CudaMat>& input_blobs, const Mat& coeffs, CudaMat& output_blob, int op_type)
{
    const CudaMat& first = input_blobs[0];
    const int plane = first.w * first.h * first.d;
    const int channels = first.c;
    float* output = static_cast<float*>(output_blob.gpu_data);
    const bool use_vector = plane % 4 == 0 && output_blob.cstep % 4 == 0;

    const int input_count = (int)input_blobs.size();
    for (int begin = 0; begin < input_count; begin += eltwise_cuda_max_chunk_inputs)
    {
        const int end = begin + eltwise_cuda_max_chunk_inputs < input_count ? begin + eltwise_cuda_max_chunk_inputs : input_count;
        EltwiseParam<float> param = {};
        fill_chunk_param(input_blobs, coeffs, begin, end, begin != 0, param);

        if (op_type == 0)
            launch_eltwise<0>(param, output, plane, channels, output_blob.cstep, use_vector);
        else if (op_type == 1)
            launch_eltwise<1>(param, output, plane, channels, output_blob.cstep, use_vector);
        else
            launch_eltwise<2>(param, output, plane, channels, output_blob.cstep, use_vector);
        const int ret = eltwise_check_launch();
        if (ret != 0)
            return ret;
    }

    return 0;
}

template<typename T>
struct EltwiseNarrowParam
{
    EltwiseParam<T> chunk;
    size_t strides[eltwise_cuda_max_chunk_inputs];
};

template<typename T>
__global__ void eltwise_narrow_kernel(EltwiseNarrowParam<T> args, T* output, float* partial, int op_type,
                                      int count, int plane, size_t cstep, bool last)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const EltwiseParam<T>& param = args.chunk;
    const unsigned int q = i / plane;
    const unsigned int inner = i - q * plane;
    float value = param.accumulate ? partial[i] : (float)param.inputs[0][q * args.strides[0] + inner];
    if (!param.accumulate && op_type == Eltwise::Operation_SUM)
        value = __fmul_rn(value, param.coeffs[0]);

    for (int j = param.accumulate ? 0 : 1; j < param.count; j++)
    {
        const float input = param.inputs[j][q * args.strides[j] + inner];
        if (op_type == Eltwise::Operation_PROD)
            value = __fmul_rn(value, input);
        else if (op_type == Eltwise::Operation_SUM)
            value = eltwise_sum_scalar(value, input, param.coeffs[j]);
        else
            value = eltwise_max_scalar(value, input);
    }
    if (last)
        output[q * cstep + inner] = value;
    else
        partial[i] = value;
}

template<typename T>
int launch_eltwise_narrow(const std::vector<CudaMat>& inputs, const Mat& coeffs, CudaMat& output,
                          int op_type, int plane, CudaAllocator* workspace_allocator)
{
    if (op_type == Eltwise::Operation_SUM && coeffs.w == 0 && inputs.size() == 2)
        return launch_sum2<T>(inputs[0], inputs[1], output, plane);

    const int count = plane * output.c;
    const int threads_per_block = 256;
    const int blocks_per_grid = (count - 1) / threads_per_block + 1;
    T* dst = static_cast<T*>(output.gpu_data);

    // Preserve FP32 state between chunks and round only on the last write.
    const int input_count = (int)inputs.size();
    CudaMat partial;
    if (input_count > eltwise_cuda_max_chunk_inputs)
    {
        partial.create(count, sizeof(float), workspace_allocator);
        if (partial.empty())
            return -100;
    }

    for (int begin = 0; begin < input_count; begin += eltwise_cuda_max_chunk_inputs)
    {
        const int end = begin + eltwise_cuda_max_chunk_inputs < input_count ? begin + eltwise_cuda_max_chunk_inputs : input_count;
        EltwiseNarrowParam<T> param = {};
        fill_chunk_param(inputs, coeffs, begin, end, begin != 0, param.chunk);
        for (int j = begin; j < end; j++)
            param.strides[j - begin] = inputs[j].cstep;
        eltwise_narrow_kernel<<<blocks_per_grid, threads_per_block>>>(
            param, dst, static_cast<float*>(partial.gpu_data), op_type, count, plane, output.cstep, end == input_count);
        const int ret = eltwise_check_launch();
        if (ret != 0)
            return ret;
    }
    return 0;
}

} // namespace

int eltwise_cuda(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, int op_type, const Mat& coeffs, const Option& opt)
{
    if (input_blobs.size() < 2 || op_type < 0 || op_type > 2)
        return -1;

    const CudaMat& first = input_blobs[0];
    if (first.dims < 1 || first.dims > 4 || first.gpu_data == 0
        || (first.elemsize != 4u && (first.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))))
        return -1;

    const size_t plane = (size_t)first.w * first.h * first.d;
    if (plane == 0 || first.c <= 0 || plane > (size_t)INT_MAX / first.c)
        return -1;

    const bool sum2 = op_type == Eltwise::Operation_SUM && coeffs.w == 0 && input_blobs.size() == 2;
    for (size_t i = 0; i < input_blobs.size(); i++)
    {
        const CudaMat& input_blob = input_blobs[i];
        if (input_blob.dims != first.dims
                || input_blob.w != first.w
                || input_blob.h != first.h
                || input_blob.d != first.d
                || input_blob.c != first.c
                || input_blob.elemsize != first.elemsize
                || input_blob.cstep < plane
                || (first.elemsize == 4u && !sum2 && input_blob.c > 1 && input_blob.cstep != first.cstep)
                || input_blob.gpu_data == 0)
            return -1;
    }

    if (coeffs.w != 0)
    {
        if (coeffs.w != (int)input_blobs.size() || !coeffs.data || coeffs.elemsize != sizeof(float) || coeffs.elempack != 1)
            return -1;
    }

    if (!ensure_output(input_blobs, output_blob, opt.blob_cudaallocator))
        return -100;

    if (first.elemsize == 2u)
    {
        if (opt.use_bf16_storage)
            return launch_eltwise_narrow<EltwiseStorage16<true>>(input_blobs, coeffs, output_blob, op_type, (int)plane, opt.workspace_cudaallocator);
        return launch_eltwise_narrow<EltwiseStorage16<false>>(input_blobs, coeffs, output_blob, op_type, (int)plane, opt.workspace_cudaallocator);
    }

    if (sum2)
        return launch_sum2<float>(first, input_blobs[1], output_blob, (int)plane);

    if (first.c > 1 && output_blob.cstep != first.cstep)
        return -1;
    return launch_eltwise_chunks(input_blobs, coeffs, output_blob, op_type);
}

} // namespace ncnn

#endif // NCNN_CUDA
