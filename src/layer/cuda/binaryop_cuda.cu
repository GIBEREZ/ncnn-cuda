// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "binaryop_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>

namespace ncnn {

struct BinaryOpShape
{
    int dims;
    int w;
    int h;
    int d;
    int c;
};

template<int op_type>
static __device__ __forceinline__ float binaryop_apply_fp32(float a, float b)
{
    if (op_type == BinaryOp::Operation_ADD)
        return a + b;

    return a * b;
}

static void binaryop_expand_shape(const CudaMat& source, const CudaMat& other, int outdims, BinaryOpShape& shape)
{
    shape.dims = outdims;
    shape.w = source.w;
    shape.h = source.h;
    shape.d = source.d;
    shape.c = source.c;

    if (source.dims < outdims)
    {
        if (outdims == 2)
        {
            if (source.w == other.h)
            {
                shape.w = 1;
                shape.h = source.w;
            }
            else
            {
                shape.w = source.w;
                shape.h = 1;
            }
        }
        if (outdims == 3 && source.dims == 1)
        {
            if (source.w == other.c)
            {
                shape.w = 1;
                shape.h = 1;
                shape.c = source.w;
            }
            else
            {
                shape.w = source.w;
                shape.h = 1;
                shape.c = 1;
            }
        }
        if (outdims == 3 && source.dims == 2)
        {
            shape.w = 1;
            shape.h = source.w;
            shape.c = source.h;
        }
        if (outdims == 4 && source.dims == 1)
        {
            if (source.w == other.c)
            {
                shape.w = 1;
                shape.h = 1;
                shape.d = 1;
                shape.c = source.w;
            }
            else
            {
                shape.w = source.w;
                shape.h = 1;
                shape.d = 1;
                shape.c = 1;
            }
        }
        if (outdims == 4 && source.dims == 2)
        {
            shape.w = 1;
            shape.h = 1;
            shape.d = source.w;
            shape.c = source.h;
        }
        if (outdims == 4 && source.dims == 3)
        {
            shape.w = 1;
            shape.h = source.w;
            shape.d = source.h;
            shape.c = source.c;
        }
    }
}

static bool binaryop_output_shape_matches(const CudaMat& top_blob, int outdims, int outw, int outh, int outd, int outc)
{
    return !top_blob.empty()
           && top_blob.dims == outdims
           && top_blob.w == outw
           && top_blob.h == outh
           && top_blob.d == outd
           && top_blob.c == outc
           && top_blob.elemsize == sizeof(float);
}

static bool binaryop_is_same_shape(const CudaMat& a, const CudaMat& b)
{
    return a.dims == b.dims
           && a.w == b.w
           && a.h == b.h
           && a.d == b.d
           && a.c == b.c
           && a.cstep == b.cstep;
}

template<int op_type>
__global__ void binaryop_same_shape_fp32(const float* a, const float* b, float* out, int size)
{
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (index + 3 < size)
    {
        const float4 va = *reinterpret_cast<const float4*>(a + index);
        const float4 vb = *reinterpret_cast<const float4*>(b + index);
        float4 vc;
        vc.x = binaryop_apply_fp32<op_type>(va.x, vb.x);
        vc.y = binaryop_apply_fp32<op_type>(va.y, vb.y);
        vc.z = binaryop_apply_fp32<op_type>(va.z, vb.z);
        vc.w = binaryop_apply_fp32<op_type>(va.w, vb.w);
        *reinterpret_cast<float4*>(out + index) = vc;
    }
    else
    {
        for (int i = index; i < size; i++)
        {
            out[i] = binaryop_apply_fp32<op_type>(a[i], b[i]);
        }
    }
}

template<int op_type>
__global__ void binaryop_scalar_fp32(float* data, float b, int size)
{
    const int index = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (index + 3 < size)
    {
        const float4 v = *reinterpret_cast<const float4*>(data + index);
        float4 result;
        result.x = binaryop_apply_fp32<op_type>(v.x, b);
        result.y = binaryop_apply_fp32<op_type>(v.y, b);
        result.z = binaryop_apply_fp32<op_type>(v.z, b);
        result.w = binaryop_apply_fp32<op_type>(v.w, b);
        *reinterpret_cast<float4*>(data + index) = result;
    }
    else
    {
        for (int i = index; i < size; i++)
        {
            data[i] = binaryop_apply_fp32<op_type>(data[i], b);
        }
    }
}

static __device__ __forceinline__ int binaryop_source_index(
    int x, int y, int z, int q,
    int src_w, int src_h, int src_d, int src_c,
    int src_dims, int src_plane, size_t src_cstep)
{
    x = min(x, src_w - 1);
    y = min(y, src_h - 1);
    z = min(z, src_d - 1);
    q = min(q, src_c - 1);

    const int flat = ((q * src_d + z) * src_h + y) * src_w + x;
    if (src_dims < 3)
        return flat;

    const int channel = flat / src_plane;
    return (int)((size_t)channel * src_cstep + flat - channel * src_plane);
}

template<int op_type>
__global__ void binaryop_broadcast_fp32(
    const float* a,
    const float* b,
    float* out,
    int outw,
    int outh,
    int outd,
    int outc,
    size_t outcstep,
    int aw,
    int ah,
    int ad,
    int ac,
    int adims,
    int aplane,
    size_t acstep,
    int bw,
    int bh,
    int bd,
    int bc,
    int bdims,
    int bplane,
    size_t bcstep,
    int output_size)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= output_size)
        return;

    int remaining = index;
    const int x = remaining % outw;
    remaining /= outw;
    const int y = remaining % outh;
    remaining /= outh;
    const int z = remaining % outd;
    const int q = remaining / outd;

    const int ai = binaryop_source_index(x, y, z, q, aw, ah, ad, ac, adims, aplane, acstep);
    const int bi = binaryop_source_index(x, y, z, q, bw, bh, bd, bc, bdims, bplane, bcstep);
    const size_t oi = (size_t)q * outcstep + (size_t)z * outw * outh + (size_t)y * outw + x;

    out[oi] = binaryop_apply_fp32<op_type>(a[ai], b[bi]);
}

static int binaryop_launch_threads(int work_items)
{
    const int threads = 256;
    return (work_items + threads - 1) / threads;
}

template<int op_type>
static int binaryop_launch_fp32(
    const CudaMat& a,
    const CudaMat& b,
    CudaMat& top_blob,
    const BinaryOpShape& ashape,
    const BinaryOpShape& bshape,
    int outw,
    int outh,
    int outd,
    int outc,
    int output_size)
{
    cudaGetLastError();

    if (binaryop_is_same_shape(a, b) && top_blob.cstep == a.cstep && top_blob.total() == a.total())
    {
        const int size = a.total();
        const int blocks = binaryop_launch_threads((size + 3) / 4);
        binaryop_same_shape_fp32<op_type><<<blocks, 256>>>(
            static_cast<const float*>(a.gpu_data),
            static_cast<const float*>(b.gpu_data),
            static_cast<float*>(top_blob.gpu_data),
            size);
    }
    else
    {
        const int blocks = binaryop_launch_threads(output_size);
        const int aplane = a.w * a.h * a.d;
        const int bplane = b.w * b.h * b.d;

        binaryop_broadcast_fp32<op_type><<<blocks, 256>>>(
            static_cast<const float*>(a.gpu_data),
            static_cast<const float*>(b.gpu_data),
            static_cast<float*>(top_blob.gpu_data),
            outw, outh, outd, outc, top_blob.cstep,
            ashape.w, ashape.h, ashape.d, ashape.c, a.dims, aplane, a.cstep,
            bshape.w, bshape.h, bshape.d, bshape.c, b.dims, bplane, b.cstep,
            output_size);
    }

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int binaryop_cuda(const CudaMat& a, const CudaMat& b, CudaMat& top_blob, int op_type, CudaAllocator* allocator)
{
    if (a.empty() || b.empty() || a.gpu_data == nullptr || b.gpu_data == nullptr
            || a.elemsize != sizeof(float) || b.elemsize != sizeof(float))
        return -100;

    if (op_type != BinaryOp::Operation_ADD && op_type != BinaryOp::Operation_MUL)
        return -100;

    const int outdims = std::max(a.dims, b.dims);
    if (outdims < 1 || outdims > 4)
        return -100;

    BinaryOpShape ashape;
    BinaryOpShape bshape;
    binaryop_expand_shape(a, b, outdims, ashape);
    binaryop_expand_shape(b, a, outdims, bshape);

    const int outw = std::max(ashape.w, bshape.w);
    const int outh = std::max(ashape.h, bshape.h);
    const int outd = std::max(ashape.d, bshape.d);
    const int outc = std::max(ashape.c, bshape.c);

    const long long output_size64 = (long long)outw * outh * outd * outc;
    if (output_size64 <= 0 || output_size64 > INT_MAX)
        return -100;

    const int output_size = (int)output_size64;

    if (!binaryop_output_shape_matches(top_blob, outdims, outw, outh, outd, outc)
            || top_blob.allocator != allocator || top_blob.gpu_data == a.gpu_data || top_blob.gpu_data == b.gpu_data)
    {
        CudaMat output;
        if (outdims == 1)
            output.create(outw, sizeof(float), allocator);
        if (outdims == 2)
            output.create(outw, outh, sizeof(float), allocator);
        if (outdims == 3)
            output.create(outw, outh, outc, sizeof(float), allocator);
        if (outdims == 4)
            output.create(outw, outh, outd, outc, sizeof(float), allocator);

        if (output.empty())
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward error: output allocation failed for w=%d,h=%d,d=%d,c=%d,dims=%d", outw, outh, outd, outc, outdims);
            return -100;
        }

        top_blob = output;
    }

    if (op_type == BinaryOp::Operation_ADD)
        return binaryop_launch_fp32<BinaryOp::Operation_ADD>(a, b, top_blob, ashape, bshape, outw, outh, outd, outc, output_size);

    return binaryop_launch_fp32<BinaryOp::Operation_MUL>(a, b, top_blob, ashape, bshape, outw, outh, outd, outc, output_size);
}

int binaryop_inplace_cuda(CudaMat& bottom_top_blob, float b, int op_type)
{
    if (bottom_top_blob.empty() || bottom_top_blob.gpu_data == nullptr || bottom_top_blob.elemsize != sizeof(float))
        return -100;

    if (op_type != BinaryOp::Operation_ADD && op_type != BinaryOp::Operation_MUL)
        return -100;

    const int size = bottom_top_blob.total();
    if (size == 0)
        return 0;

    cudaGetLastError();
    const int blocks = binaryop_launch_threads((size + 3) / 4);
    if (op_type == BinaryOp::Operation_ADD)
        binaryop_scalar_fp32<BinaryOp::Operation_ADD><<<blocks, 256>>>(static_cast<float*>(bottom_top_blob.gpu_data), b, size);
    else
        binaryop_scalar_fp32<BinaryOp::Operation_MUL><<<blocks, 256>>>(static_cast<float*>(bottom_top_blob.gpu_data), b, size);

    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // namespace ncnn

#endif // NCNN_CUDA
