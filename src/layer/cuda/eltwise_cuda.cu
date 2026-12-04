// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "eltwise_cuda.h"

#include <cuda_runtime.h>

#include <climits>

namespace ncnn {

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
__global__ void eltwise_scalar_kernel(EltwiseParam param, float* output, int plane, int cstep)
{
    const int inner = blockIdx.x * blockDim.x + threadIdx.x;
    if (inner >= plane)
        return;

    const int channel = blockIdx.y;
    const int offset = channel * cstep + inner;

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
__global__ void eltwise_vector_kernel(EltwiseParam param, float4* output, int plane_vectors, int cstep)
{
    const int inner = blockIdx.x * blockDim.x + threadIdx.x;
    if (inner >= plane_vectors)
        return;

    const int channel = blockIdx.y;
    const int offset = channel * cstep + inner;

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

bool output_matches(const CudaMat& top_blob, const CudaMat& reference)
{
    return !top_blob.empty()
           && top_blob.dims == reference.dims
           && top_blob.w == reference.w
           && top_blob.h == reference.h
           && top_blob.d == reference.d
           && top_blob.c == reference.c
           && top_blob.elemsize == sizeof(float)
           && top_blob.gpu_data != 0;
}

bool output_aliases_input(const CudaMat& top_blob, const std::vector<CudaMat>& bottom_blobs)
{
    for (size_t i = 0; i < bottom_blobs.size(); i++)
    {
        if (top_blob.gpu_data == bottom_blobs[i].gpu_data)
            return true;
    }
    return false;
}

bool ensure_output(const std::vector<CudaMat>& bottom_blobs, CudaMat& top_blob)
{
    CudaMat output;
    if (output_matches(top_blob, bottom_blobs[0]) && !output_aliases_input(top_blob, bottom_blobs))
    {
        output = top_blob;
    }
    else
    {
        output.create_like(bottom_blobs[0]);
        if (output.empty())
            return false;
    }

    top_blob = output;
    return true;
}

void fill_chunk_param(const std::vector<CudaMat>& bottom_blobs, const Mat& coeffs, int begin, int end, bool accumulate, EltwiseParam& param)
{
    param.count = end - begin;
    param.accumulate = accumulate ? 1 : 0;

    for (int i = 0; i < param.count; i++)
    {
        const int input_index = begin + i;
        param.inputs[i] = static_cast<const float*>(bottom_blobs[input_index].gpu_data);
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
        const dim3 grid((plane_vectors + threads - 1) / threads, channels);
        eltwise_vector_kernel<OperationType><<<grid, threads>>>(param, reinterpret_cast<float4*>(output), plane_vectors, cstep / 4);
    }
    else
    {
        const dim3 grid((plane + threads - 1) / threads, channels);
        eltwise_scalar_kernel<OperationType><<<grid, threads>>>(param, output, plane, cstep);
    }
}

int launch_eltwise_chunks(const std::vector<CudaMat>& bottom_blobs, const Mat& coeffs, CudaMat& top_blob, int op_type)
{
    const CudaMat& first = bottom_blobs[0];
    const int plane = first.w * first.h * first.d;
    const int channels = first.c;
    float* output = static_cast<float*>(top_blob.gpu_data);
    const bool use_vector = plane % 4 == 0 && top_blob.cstep % 4 == 0;

    const int input_count = (int)bottom_blobs.size();
    for (int begin = 0; begin < input_count; begin += eltwise_cuda_max_chunk_inputs)
    {
        const int end = begin + eltwise_cuda_max_chunk_inputs < input_count ? begin + eltwise_cuda_max_chunk_inputs : input_count;
        EltwiseParam param = {};
        fill_chunk_param(bottom_blobs, coeffs, begin, end, begin != 0, param);

        if (op_type == 0)
            launch_eltwise<0>(param, output, plane, channels, top_blob.cstep, use_vector);
        else if (op_type == 1)
            launch_eltwise<1>(param, output, plane, channels, top_blob.cstep, use_vector);
        else
            launch_eltwise<2>(param, output, plane, channels, top_blob.cstep, use_vector);
    }

    const cudaError_t error = cudaGetLastError();
    return error == cudaSuccess ? 0 : -2;
}

} // namespace

int eltwise_cuda(const std::vector<CudaMat>& bottom_blobs, CudaMat& top_blob, int op_type, const Mat& coeffs)
{
    if (bottom_blobs.size() < 2 || op_type < 0 || op_type > 2)
        return -1;

    const CudaMat& first = bottom_blobs[0];
    if (first.dims < 1 || first.dims > 4 || first.elemsize != sizeof(float) || first.gpu_data == 0)
        return -1;

    const size_t plane = (size_t)first.w * first.h * first.d;
    if (plane == 0 || plane > INT_MAX)
        return -1;

    for (size_t i = 0; i < bottom_blobs.size(); i++)
    {
        const CudaMat& bottom_blob = bottom_blobs[i];
        if (bottom_blob.dims != first.dims
                || bottom_blob.w != first.w
                || bottom_blob.h != first.h
                || bottom_blob.d != first.d
                || bottom_blob.c != first.c
                || bottom_blob.elemsize != sizeof(float)
                || bottom_blob.gpu_data == 0)
            return -1;
    }

    if (coeffs.w != 0)
    {
        if (coeffs.w != (int)bottom_blobs.size() || !coeffs.data)
            return -1;
    }

    if (!ensure_output(bottom_blobs, top_blob))
        return -100;

    return launch_eltwise_chunks(bottom_blobs, coeffs, top_blob, op_type);
}

} // namespace ncnn
