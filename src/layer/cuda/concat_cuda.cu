// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "concat_cuda.h"

namespace ncnn {

namespace {

const int concat_cuda_max_static_inputs = 64;

struct ConcatParam
{
    const float* inputs[concat_cuda_max_static_inputs];
    int offsets[concat_cuda_max_static_inputs + 1];
    int sizes[concat_cuda_max_static_inputs];
    int csteps[concat_cuda_max_static_inputs];
    int count;
};

__device__ __forceinline__ int find_branch(const ConcatParam& p, int coordinate)
{
    int lo = 0;
    int hi = p.count;

    while (lo + 1 < hi)
    {
        int mid = (lo + hi) >> 1;
        if (coordinate < p.offsets[mid])
            hi = mid;
        else
            lo = mid;
    }

    return lo;
}

__device__ __forceinline__ bool branch_contains(const ConcatParam& p, int branch, int coordinate)
{
    return coordinate >= p.offsets[branch] && coordinate < p.offsets[branch + 1];
}

__global__ void concat_contiguous_copy_kernel(ConcatParam p, float* output, int total)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;

    int branch = find_branch(p, idx);
    if (!branch_contains(p, branch, idx))
        return;

    output[idx] = p.inputs[branch][idx - p.offsets[branch]];
}

__global__ void concat_contiguous_copy4_kernel(ConcatParam p, float* output, int total_vectors)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_vectors)
        return;

    int element = idx * 4;
    int branch = find_branch(p, element);
    if (!branch_contains(p, branch, element))
        return;

    reinterpret_cast<float4*>(output)[idx] = reinterpret_cast<const float4*>(p.inputs[branch])[(element - p.offsets[branch]) >> 2];
}

__global__ void concat_channel_kernel(ConcatParam p, float* output, int out_cstep, int plane)
{
    int inner = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y;
    if (inner >= plane)
        return;

    int branch = find_branch(p, q);
    if (!branch_contains(p, branch, q))
        return;

    output[q * out_cstep + inner] = p.inputs[branch][(q - p.offsets[branch]) * p.csteps[branch] + inner];
}

__global__ void concat_channel4_kernel(ConcatParam p, float* output, int out_cstep, int plane_vectors)
{
    int inner = blockIdx.x * blockDim.x + threadIdx.x;
    int q = blockIdx.y;
    if (inner >= plane_vectors)
        return;

    int branch = find_branch(p, q);
    if (!branch_contains(p, branch, q))
        return;

    const float4* input4 = reinterpret_cast<const float4*>(p.inputs[branch]);
    float4* output4 = reinterpret_cast<float4*>(output);
    output4[q * (out_cstep >> 2) + inner] = input4[(q - p.offsets[branch]) * (p.csteps[branch] >> 2) + inner];
}

__global__ void concat_2d_axis1_kernel(ConcatParam p, float* output, int top_w)
{
    int offset = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (offset >= top_w)
        return;

    int branch = find_branch(p, offset);
    if (!branch_contains(p, branch, offset))
        return;

    output[row * top_w + offset] = p.inputs[branch][row * p.sizes[branch] + offset - p.offsets[branch]];
}

__global__ void concat_2d_axis1_4_kernel(ConcatParam p, float* output, int top_w_vectors)
{
    int vector = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (vector >= top_w_vectors)
        return;

    int offset = vector * 4;
    int branch = find_branch(p, offset);
    if (!branch_contains(p, branch, offset))
        return;

    reinterpret_cast<float4*>(output)[row * top_w_vectors + vector] =
        reinterpret_cast<const float4*>(p.inputs[branch])[row * (p.sizes[branch] >> 2) + ((offset - p.offsets[branch]) >> 2)];
}

__global__ void concat_height_kernel(ConcatParam p, float* output, int out_cstep, int w, int top_h)
{
    int inner = blockIdx.x * blockDim.x + threadIdx.x;
    int depth = blockIdx.y;
    int q = blockIdx.z;
    int plane = top_h * w;
    if (inner >= plane)
        return;

    int output_row = inner / w;
    int col = inner - output_row * w;
    int branch = find_branch(p, output_row);
    if (!branch_contains(p, branch, output_row))
        return;

    int input_row = output_row - p.offsets[branch];
    const float* input = p.inputs[branch] + q * p.csteps[branch] + depth * p.sizes[branch] * w;
    output[q * out_cstep + depth * plane + inner] = input[input_row * w + col];
}

__global__ void concat_height4_kernel(ConcatParam p, float* output, int out_cstep, int w, int top_h)
{
    int vector = blockIdx.x * blockDim.x + threadIdx.x;
    int depth = blockIdx.y;
    int q = blockIdx.z;
    int plane_vectors = top_h * (w >> 2);
    if (vector >= plane_vectors)
        return;

    int element = vector * 4;
    int output_row = element / w;
    int branch = find_branch(p, output_row);
    if (!branch_contains(p, branch, output_row))
        return;

    int input_row = output_row - p.offsets[branch];
    int col = element - output_row * w;
    const float4* input4 = reinterpret_cast<const float4*>(p.inputs[branch] + q * p.csteps[branch] + depth * p.sizes[branch] * w);
    float4* output4 = reinterpret_cast<float4*>(output + q * out_cstep + depth * top_h * w);
    output4[vector] = input4[input_row * (w >> 2) + (col >> 2)];
}

__global__ void concat_width_kernel(ConcatParam p, float* output, int out_cstep, int h, int d, int top_w)
{
    int offset = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int qd = blockIdx.z;
    if (offset >= top_w)
        return;

    int q = qd / d;
    int depth = qd - q * d;
    int branch = find_branch(p, offset);
    if (!branch_contains(p, branch, offset))
        return;

    const float* input = p.inputs[branch] + q * p.csteps[branch] + depth * h * p.sizes[branch];
    output[q * out_cstep + depth * h * top_w + row * top_w + offset] = input[row * p.sizes[branch] + offset - p.offsets[branch]];
}

__global__ void concat_width4_kernel(ConcatParam p, float* output, int out_cstep, int h, int d, int top_w, int top_w_vectors)
{
    int vector = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    int qd = blockIdx.z;
    if (vector >= top_w_vectors)
        return;

    int offset = vector * 4;
    int q = qd / d;
    int depth = qd - q * d;
    int branch = find_branch(p, offset);
    if (!branch_contains(p, branch, offset))
        return;

    const float4* input4 = reinterpret_cast<const float4*>(p.inputs[branch] + q * p.csteps[branch] + depth * h * p.sizes[branch]);
    float4* output4 = reinterpret_cast<float4*>(output + q * out_cstep + depth * h * top_w);
    output4[row * top_w_vectors + vector] = input4[row * (p.sizes[branch] >> 2) + ((offset - p.offsets[branch]) >> 2)];
}

__global__ void concat_depth_kernel(ConcatParam p, float* output, int out_cstep, int plane)
{
    int inner = blockIdx.x * blockDim.x + threadIdx.x;
    int depth = blockIdx.y;
    int q = blockIdx.z;
    if (inner >= plane)
        return;

    int branch = find_branch(p, depth);
    if (!branch_contains(p, branch, depth))
        return;

    output[q * out_cstep + depth * plane + inner] = p.inputs[branch][q * p.csteps[branch] + (depth - p.offsets[branch]) * plane + inner];
}

__global__ void concat_depth4_kernel(ConcatParam p, float* output, int out_cstep, int plane_vectors)
{
    int inner = blockIdx.x * blockDim.x + threadIdx.x;
    int depth = blockIdx.y;
    int q = blockIdx.z;
    if (inner >= plane_vectors)
        return;

    int branch = find_branch(p, depth);
    if (!branch_contains(p, branch, depth))
        return;

    const float4* input4 = reinterpret_cast<const float4*>(p.inputs[branch] + q * p.csteps[branch]);
    float4* output4 = reinterpret_cast<float4*>(output + q * out_cstep);
    output4[depth * plane_vectors + inner] = input4[(depth - p.offsets[branch]) * plane_vectors + inner];
}

ConcatParam make_single_input_param(const ConcatParam& p, int index)
{
    ConcatParam single = {};
    single.inputs[0] = p.inputs[index];
    single.offsets[0] = p.offsets[index];
    single.offsets[1] = p.offsets[index + 1];
    single.sizes[0] = p.sizes[index];
    single.csteps[0] = p.csteps[index];
    single.count = 1;
    return single;
}

ConcatParam make_contiguous_param(const ConcatParam& p, const std::vector<CudaMat>& bottom_blobs)
{
    ConcatParam contiguous = p;
    int offset = 0;
    for (int i = 0; i < contiguous.count; i++)
    {
        contiguous.offsets[i] = offset;
        contiguous.sizes[i] = bottom_blobs[i].w * bottom_blobs[i].h;
        offset += contiguous.sizes[i];
    }
    contiguous.offsets[contiguous.count] = offset;
    return contiguous;
}

void launch_contiguous(ConcatParam p, float* output, int total, bool use_vector)
{
    const int threads = 256;
    if (p.count <= concat_cuda_max_static_inputs)
    {
        int work = use_vector ? total / 4 : total;
        int blocks = (work + threads - 1) / threads;
        if (use_vector)
            concat_contiguous_copy4_kernel<<<blocks, threads>>>(p, output, work);
        else
            concat_contiguous_copy_kernel<<<blocks, threads>>>(p, output, total);
        return;
    }

    for (int i = 0; i < p.count; i++)
    {
        ConcatParam single = make_single_input_param(p, i);
        int work = use_vector ? total / 4 : total;
        int blocks = (work + threads - 1) / threads;
        if (use_vector)
            concat_contiguous_copy4_kernel<<<blocks, threads>>>(single, output, work);
        else
            concat_contiguous_copy_kernel<<<blocks, threads>>>(single, output, total);
    }
}

void launch_channel(ConcatParam p, float* output, int top_channels, int out_cstep, int plane, bool use_vector)
{
    const int threads = 256;
    if (p.count <= concat_cuda_max_static_inputs)
    {
        int work = use_vector ? plane / 4 : plane;
        dim3 grid((work + threads - 1) / threads, top_channels);
        if (use_vector)
            concat_channel4_kernel<<<grid, threads>>>(p, output, out_cstep, work);
        else
            concat_channel_kernel<<<grid, threads>>>(p, output, out_cstep, plane);
        return;
    }

    int work = use_vector ? plane / 4 : plane;
    dim3 grid((work + threads - 1) / threads, top_channels);
    for (int i = 0; i < p.count; i++)
    {
        ConcatParam single = make_single_input_param(p, i);
        if (use_vector)
            concat_channel4_kernel<<<grid, threads>>>(single, output, out_cstep, work);
        else
            concat_channel_kernel<<<grid, threads>>>(single, output, out_cstep, plane);
    }
}

void launch_2d_axis1(ConcatParam p, float* output, int h, int top_w, bool use_vector)
{
    const int threads = 256;
    if (p.count <= concat_cuda_max_static_inputs)
    {
        int work = use_vector ? top_w / 4 : top_w;
        dim3 grid((work + threads - 1) / threads, h);
        if (use_vector)
            concat_2d_axis1_4_kernel<<<grid, threads>>>(p, output, work);
        else
            concat_2d_axis1_kernel<<<grid, threads>>>(p, output, top_w);
        return;
    }

    int work = use_vector ? top_w / 4 : top_w;
    dim3 grid((work + threads - 1) / threads, h);
    for (int i = 0; i < p.count; i++)
    {
        ConcatParam single = make_single_input_param(p, i);
        if (use_vector)
            concat_2d_axis1_4_kernel<<<grid, threads>>>(single, output, work);
        else
            concat_2d_axis1_kernel<<<grid, threads>>>(single, output, top_w);
    }
}

void launch_height(ConcatParam p, float* output, int channels, int d, int out_cstep, int w, int top_h, bool use_vector)
{
    const int threads = 256;
    if (p.count <= concat_cuda_max_static_inputs)
    {
        int work = use_vector ? top_h * (w / 4) : top_h * w;
        dim3 grid((work + threads - 1) / threads, d, channels);
        if (use_vector)
            concat_height4_kernel<<<grid, threads>>>(p, output, out_cstep, w, top_h);
        else
            concat_height_kernel<<<grid, threads>>>(p, output, out_cstep, w, top_h);
        return;
    }

    int work = use_vector ? top_h * (w / 4) : top_h * w;
    dim3 grid((work + threads - 1) / threads, d, channels);
    for (int i = 0; i < p.count; i++)
    {
        ConcatParam single = make_single_input_param(p, i);
        if (use_vector)
            concat_height4_kernel<<<grid, threads>>>(single, output, out_cstep, w, top_h);
        else
            concat_height_kernel<<<grid, threads>>>(single, output, out_cstep, w, top_h);
    }
}

void launch_width(ConcatParam p, float* output, int channels, int d, int h, int out_cstep, int top_w, bool use_vector)
{
    const int threads = 256;
    if (p.count <= concat_cuda_max_static_inputs)
    {
        int work = use_vector ? top_w / 4 : top_w;
        dim3 grid((work + threads - 1) / threads, h, channels * d);
        if (use_vector)
            concat_width4_kernel<<<grid, threads>>>(p, output, out_cstep, h, d, top_w, work);
        else
            concat_width_kernel<<<grid, threads>>>(p, output, out_cstep, h, d, top_w);
        return;
    }

    int work = use_vector ? top_w / 4 : top_w;
    dim3 grid((work + threads - 1) / threads, h, channels * d);
    for (int i = 0; i < p.count; i++)
    {
        ConcatParam single = make_single_input_param(p, i);
        if (use_vector)
            concat_width4_kernel<<<grid, threads>>>(single, output, out_cstep, h, d, top_w, work);
        else
            concat_width_kernel<<<grid, threads>>>(single, output, out_cstep, h, d, top_w);
    }
}

void launch_depth(ConcatParam p, float* output, int channels, int top_d, int out_cstep, int plane, bool use_vector)
{
    const int threads = 256;
    if (p.count <= concat_cuda_max_static_inputs)
    {
        int work = use_vector ? plane / 4 : plane;
        dim3 grid((work + threads - 1) / threads, top_d, channels);
        if (use_vector)
            concat_depth4_kernel<<<grid, threads>>>(p, output, out_cstep, work);
        else
            concat_depth_kernel<<<grid, threads>>>(p, output, out_cstep, plane);
        return;
    }

    int work = use_vector ? plane / 4 : plane;
    dim3 grid((work + threads - 1) / threads, top_d, channels);
    for (int i = 0; i < p.count; i++)
    {
        ConcatParam single = make_single_input_param(p, i);
        if (use_vector)
            concat_depth4_kernel<<<grid, threads>>>(single, output, out_cstep, work);
        else
            concat_depth_kernel<<<grid, threads>>>(single, output, out_cstep, plane);
    }
}

bool output_matches(const CudaMat& top_blob, int dims, int w, int h, int d, int c, size_t elemsize)
{
    if (top_blob.empty() || !top_blob.refcount || *top_blob.refcount != 1)
        return false;
    if (top_blob.dims != dims || top_blob.elemsize != elemsize)
        return false;
    if (dims == 1)
        return top_blob.w == w;
    if (dims == 2)
        return top_blob.w == w && top_blob.h == h;
    if (dims == 3)
        return top_blob.w == w && top_blob.h == h && top_blob.d == d && top_blob.c == c;
    return top_blob.w == w && top_blob.h == h && top_blob.d == d && top_blob.c == c;
}

bool all_sizes_divisible(const ConcatParam& p, int divisor)
{
    for (int i = 0; i < p.count; i++)
    {
        if (p.sizes[i] % divisor != 0)
            return false;
    }
    return true;
}

} // namespace

int concat_cuda(const std::vector<CudaMat>& bottom_blobs, CudaMat& top_blob, int axis)
{
    const int dims = bottom_blobs[0].dims;
    if (dims < 1 || dims > 4 || bottom_blobs[0].elemsize != sizeof(float))
        return -1;
    if (dims > 1 && (axis < 0 || axis >= dims))
        return -1;

    ConcatParam param = {};
    param.count = (int)bottom_blobs.size();
    for (int i = 0; i < param.count; i++)
    {
        const CudaMat& bottom_blob = bottom_blobs[i];
        if (bottom_blob.dims != dims || bottom_blob.elemsize != sizeof(float))
            return -1;

        param.inputs[i] = static_cast<const float*>(bottom_blob.gpu_data);
        param.csteps[i] = (int)bottom_blob.cstep;
        param.offsets[i] = i == 0 ? 0 : param.offsets[i - 1] + param.sizes[i - 1];

        if (dims == 1)
            param.sizes[i] = bottom_blob.w;
        else if (dims == 2)
            param.sizes[i] = axis == 0 ? bottom_blob.h : bottom_blob.w;
        else if (dims == 3)
            param.sizes[i] = axis == 0 ? bottom_blob.c : axis == 1 ? bottom_blob.h : bottom_blob.w;
        else
            param.sizes[i] = axis == 0 ? bottom_blob.c : axis == 1 ? bottom_blob.d : axis == 2 ? bottom_blob.h : bottom_blob.w;
    }
    param.offsets[param.count] = param.offsets[param.count - 1] + param.sizes[param.count - 1];

    const CudaMat& first = bottom_blobs[0];
    const int w = first.w;
    const int h = first.h;
    const int d = first.d;
    const int c = first.c;
    const int concat_size = param.offsets[param.count];

    int outw = w;
    int outh = h;
    int outd = d;
    int outc = c;
    if (dims == 1)
        outw = concat_size;
    else if (dims == 2)
        axis == 0 ? outh = concat_size : outw = concat_size;
    else if (dims == 3)
        axis == 0 ? outc = concat_size : axis == 1 ? outh = concat_size : outw = concat_size;
    else
        axis == 0 ? outc = concat_size : axis == 1 ? outd = concat_size : axis == 2 ? outh = concat_size : outw = concat_size;

    if (!output_matches(top_blob, dims, outw, outh, outd, outc, sizeof(float)))
    {
        top_blob.release();
        if (dims == 1)
            top_blob.create(outw, sizeof(float));
        else if (dims == 2)
            top_blob.create(outw, outh, sizeof(float));
        else
            top_blob.create(outw, outh, outd, outc, sizeof(float));
        if (top_blob.empty())
            return -100;
        top_blob.dims = dims;
    }

    float* output = static_cast<float*>(top_blob.gpu_data);
    if (dims == 1)
    {
        ConcatParam contiguous = make_contiguous_param(param, bottom_blobs);
        bool use_vector = contiguous.offsets[contiguous.count] % 4 == 0 && all_sizes_divisible(contiguous, 4);
        launch_contiguous(contiguous, output, contiguous.offsets[contiguous.count], use_vector);
    }
    else if (dims == 2 && axis == 0)
    {
        ConcatParam contiguous = make_contiguous_param(param, bottom_blobs);
        bool use_vector = contiguous.offsets[contiguous.count] % 4 == 0 && all_sizes_divisible(contiguous, 4);
        launch_contiguous(contiguous, output, contiguous.offsets[contiguous.count], use_vector);
    }
    else if (dims == 2)
    {
        bool use_vector = outw % 4 == 0 && all_sizes_divisible(param, 4);
        launch_2d_axis1(param, output, outh, outw, use_vector);
    }
    else if (axis == 0)
    {
        int plane = outw * outh * outd;
        bool use_vector = plane % 4 == 0 && (int)top_blob.cstep % 4 == 0;
        launch_channel(param, output, outc, (int)top_blob.cstep, plane, use_vector);
    }
    else if ((dims == 3 && axis == 1) || (dims == 4 && axis == 2))
    {
        bool use_vector = outw % 4 == 0;
        launch_height(param, output, outc, outd, (int)top_blob.cstep, outw, outh, use_vector);
    }
    else if ((dims == 3 && axis == 2) || (dims == 4 && axis == 3))
    {
        bool use_vector = outw % 4 == 0 && all_sizes_divisible(param, 4);
        launch_width(param, output, outc, outd, outh, (int)top_blob.cstep, outw, use_vector);
    }
    else if (dims == 4 && axis == 1)
    {
        int plane = outw * outh;
        bool use_vector = plane % 4 == 0;
        launch_depth(param, output, outc, outd, (int)top_blob.cstep, plane, use_vector);
    }
    else
    {
        return -1;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("CUDA Concat failed: %s", cudaGetErrorString(err));
        return -1;
    }

    return 0;
}

} // namespace ncnn
