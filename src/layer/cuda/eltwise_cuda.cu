// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "eltwise_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

#include <climits>

namespace ncnn {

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

struct EltwiseParam
{
    const float* inputs[eltwise_cuda_max_chunk_inputs];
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
__global__ void eltwise_scalar_kernel(EltwiseParam param, float* output, int count, int plane, int cstep)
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
__global__ void eltwise_vector_kernel(EltwiseParam param, float4* output, int count, int plane, int cstep)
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
__global__ void eltwise_sum2_dense_kernel(const float4* a, const float4* b, float4* output, int count)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const float4 x = a[i];
    const float4 y = b[i];
    output[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
}

__global__ void eltwise_sum2_strided_kernel(const float* a, const float* b, float* output, int count, int plane,
                                    size_t a_stride, size_t b_stride, size_t output_stride)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    const unsigned int q = i / plane;
    const unsigned int inner = i - q * plane;
    output[q * output_stride + inner] = a[q * a_stride + inner] + b[q * b_stride + inner];
}

int launch_sum2(const CudaMat& a, const CudaMat& b, CudaMat& output, int plane)
{
    const int threads = 128;
    const unsigned int count = (unsigned int)plane * a.c;
    if (plane % 4 == 0 && (a.c == 1 || (a.cstep == plane && b.cstep == plane && output.cstep == plane)))
    {
        const unsigned int vectors = count / 4;
        eltwise_sum2_dense_kernel<<<(vectors + threads - 1) / threads, threads>>>(
            static_cast<const float4*>(a.gpu_data), static_cast<const float4*>(b.gpu_data),
            static_cast<float4*>(output.gpu_data), vectors);
    }
    else
    {
        eltwise_sum2_strided_kernel<<<(count + threads - 1) / threads, threads>>>(
            static_cast<const float*>(a.gpu_data), static_cast<const float*>(b.gpu_data),
            static_cast<float*>(output.gpu_data), count, plane, a.cstep, b.cstep, output.cstep);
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
           && output_blob.elemsize == sizeof(float)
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

void fill_chunk_param(const std::vector<CudaMat>& input_blobs, const Mat& coeffs, int begin, int end, bool accumulate, EltwiseParam& param)
{
    param.count = end - begin;
    param.accumulate = accumulate ? 1 : 0;

    for (int i = 0; i < param.count; i++)
    {
        const int input_index = begin + i;
        param.inputs[i] = static_cast<const float*>(input_blobs[input_index].gpu_data);
        param.coeffs[i] = coeffs.w == 0 ? 1.f : coeffs[input_index];
    }
}

template<int OperationType>
void launch_eltwise(EltwiseParam param, float* output, int plane, int channels, size_t output_cstep, bool use_vector)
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
        EltwiseParam param = {};
        fill_chunk_param(input_blobs, coeffs, begin, end, begin != 0, param);

        if (op_type == 0)
            launch_eltwise<0>(param, output, plane, channels, output_blob.cstep, use_vector);
        else if (op_type == 1)
            launch_eltwise<1>(param, output, plane, channels, output_blob.cstep, use_vector);
        else
            launch_eltwise<2>(param, output, plane, channels, output_blob.cstep, use_vector);
    }

    return eltwise_check_launch();
}

} // namespace

int eltwise_cuda(const std::vector<CudaMat>& input_blobs, CudaMat& output_blob, int op_type, const Mat& coeffs, CudaAllocator* allocator)
{
    if (input_blobs.size() < 2 || op_type < 0 || op_type > 2)
        return -1;

    const CudaMat& first = input_blobs[0];
    if (first.dims < 1 || first.dims > 4 || first.elemsize != sizeof(float) || first.gpu_data == 0)
        return -1;

    const size_t plane = (size_t)first.w * first.h * first.d;
    if (plane == 0 || plane > INT_MAX)
        return -1;

    for (size_t i = 0; i < input_blobs.size(); i++)
    {
        const CudaMat& input_blob = input_blobs[i];
        if (input_blob.dims != first.dims
                || input_blob.w != first.w
                || input_blob.h != first.h
                || input_blob.d != first.d
                || input_blob.c != first.c
                || input_blob.elemsize != sizeof(float)
                || input_blob.gpu_data == 0)
            return -1;
    }

    if (coeffs.w != 0)
    {
        if (coeffs.w != (int)input_blobs.size() || !coeffs.data)
            return -1;
    }

    if (!ensure_output(input_blobs, output_blob, allocator))
        return -100;

    if (op_type == Eltwise::Operation_SUM && coeffs.w == 0 && input_blobs.size() == 2)
        return launch_sum2(first, input_blobs[1], output_blob, (int)plane);

    return launch_eltwise_chunks(input_blobs, coeffs, output_blob, op_type);
}

} // namespace ncnn

#endif // NCNN_CUDA
