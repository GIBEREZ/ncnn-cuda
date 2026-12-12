// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "binaryop_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <climits>

namespace ncnn {

static int binaryop_check_launch(const char* path)
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA BinaryOp %s failed  kernel launch failed  %s", path, cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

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
    if (op_type == BinaryOp::Operation_DIV)
        return a / b;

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

static bool binaryop_output_shape_matches(const CudaMat& output_blob, int outdims, int outw, int outh, int outd, int outc, size_t elemsize)
{
    return !output_blob.empty()
           && output_blob.dims == outdims
           && output_blob.w == outw
           && output_blob.h == outh
           && output_blob.d == outd
           && output_blob.c == outc
           && output_blob.elemsize == elemsize;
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
__global__ void binaryop_same_shape_fp32_kernel(const float* a, const float* b, float* out, int size)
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
__global__ void binaryop_scalar_fp32_kernel(float* data, float b, int size)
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
__global__ void binaryop_broadcast_fp32_kernel(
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

template<bool bf16, bool half_math>
static __device__ unsigned short binaryop_apply16(unsigned short bits, float b, int op_type)
{
    const __half ha = __ushort_as_half(bits);
    if (half_math)
    {
        const __half hb = __float2half_rn(b);
        if (op_type == BinaryOp::Operation_DIV)
            return __half_as_ushort(__hdiv(ha, hb));
        if (op_type == BinaryOp::Operation_MUL)
            return __half_as_ushort(__hmul(ha, hb));
        return __half_as_ushort(__hadd(ha, hb));
    }
    const float a = bf16 ? __uint_as_float((unsigned int)bits << 16) : __half2float(ha);
    float y = op_type == BinaryOp::Operation_ADD ? a + b : op_type == BinaryOp::Operation_DIV ? a / b : a * b;
    return bf16 ? (unsigned short)((__float_as_uint(y) + 0x8000u) >> 16) : __half_as_ushort(__float2half_rn(y));
}

template<bool bf16, bool half_math, bool broadcast>
static __global__ void binaryop_16bit_kernel(const unsigned short* a, const unsigned short* b, unsigned short* out, float scalar,
                                         int op_type, BinaryOpShape as, BinaryOpShape bs, BinaryOpShape os,
                                         int a_dims, int a_plane, size_t a_cstep, int b_dims, int b_plane, size_t b_cstep,
                                         size_t out_cstep, int count)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    int ai = index, bi = index, oi = index;
    if (broadcast)
    {
        const int x = index % os.w;
        const int y = (index / os.w) % os.h;
        const int z = (index / os.w / os.h) % os.d;
        const int q = index / os.w / os.h / os.d;
        ai = binaryop_source_index(x, y, z, q, as.w, as.h, as.d, as.c, a_dims, a_plane, a_cstep);
        bi = binaryop_source_index(x, y, z, q, bs.w, bs.h, bs.d, bs.c, b_dims, b_plane, b_cstep);
        oi = q * out_cstep + (z * os.h + y) * os.w + x;
    }
    const float v = b ? (bf16 ? __uint_as_float((unsigned int)b[bi] << 16) : __half2float(__ushort_as_half(b[bi]))) : scalar;
    out[oi] = binaryop_apply16<bf16, half_math>(a[ai], v, op_type);
}

template<bool bf16, bool half_math>
static int binaryop_launch16(const CudaMat& a, const CudaMat* b, CudaMat& output, float scalar, int op_type,
                             BinaryOpShape as, BinaryOpShape bs)
{
    const unsigned short* ap = (const unsigned short*)a.gpu_data;
    const unsigned short* bp = b ? (const unsigned short*)b->gpu_data : nullptr;
    unsigned short* out = (unsigned short*)output.gpu_data;
    const BinaryOpShape os = {output.dims, output.w, output.h, output.d, output.c};
    if (!b || binaryop_is_same_shape(a, *b))
    {
        int count = output.total();
        binaryop_16bit_kernel<bf16, half_math, false><<<(count - 1) / 256 + 1, 256>>>(ap, bp, out, scalar, op_type, as, bs, os,
            0, 0, 0, 0, 0, 0, 0, count);
    }
    else
    {
        int count = os.w * os.h * os.d * os.c;
        binaryop_16bit_kernel<bf16, half_math, true><<<(count - 1) / 256 + 1, 256>>>(ap, bp, out, scalar, op_type, as, bs, os,
            a.dims, a.w * a.h * a.d, a.cstep, b->dims, b->w * b->h * b->d, b->cstep, output.cstep, count);
    }
    return binaryop_check_launch(b ? "forward" : "inplace");
}

static int binaryop_dispatch16(const CudaMat& a, const CudaMat* b, CudaMat& output, float scalar, int op_type,
                               BinaryOpShape as, BinaryOpShape bs, const Option& opt)
{
    if (opt.use_bf16_storage)
        return binaryop_launch16<true, false>(a, b, output, scalar, op_type, as, bs);
    if (!opt.use_fp16_storage)
        return -100;
    if (opt.use_fp16_arithmetic)
        return binaryop_launch16<false, true>(a, b, output, scalar, op_type, as, bs);
    return binaryop_launch16<false, false>(a, b, output, scalar, op_type, as, bs);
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
    CudaMat& output_blob,
    const BinaryOpShape& ashape,
    const BinaryOpShape& bshape,
    int outw,
    int outh,
    int outd,
    int outc,
    int output_size)
{

    if (binaryop_is_same_shape(a, b) && output_blob.cstep == a.cstep && output_blob.total() == a.total())
    {
        const int size = a.total();
        const int blocks = binaryop_launch_threads((size + 3) / 4);
        binaryop_same_shape_fp32_kernel<op_type><<<blocks, 256>>>(
            static_cast<const float*>(a.gpu_data),
            static_cast<const float*>(b.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            size);
    }
    else
    {
        const int blocks = binaryop_launch_threads(output_size);
        const int aplane = a.w * a.h * a.d;
        const int bplane = b.w * b.h * b.d;

        binaryop_broadcast_fp32_kernel<op_type><<<blocks, 256>>>(
            static_cast<const float*>(a.gpu_data),
            static_cast<const float*>(b.gpu_data),
            static_cast<float*>(output_blob.gpu_data),
            outw, outh, outd, outc, output_blob.cstep,
            ashape.w, ashape.h, ashape.d, ashape.c, a.dims, aplane, a.cstep,
            bshape.w, bshape.h, bshape.d, bshape.c, b.dims, bplane, b.cstep,
            output_size);
    }

    return binaryop_check_launch("forward");
}

int binaryop_cuda(const CudaMat& a, const CudaMat& b, CudaMat& output_blob, int op_type, const Option& opt)
{
    CudaAllocator* allocator = opt.blob_cudaallocator;
    if (a.empty() || b.empty() || a.gpu_data == nullptr || b.gpu_data == nullptr
            || a.elemsize != b.elemsize || (a.elemsize != 4u && a.elemsize != 2u))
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

    if (!binaryop_output_shape_matches(output_blob, outdims, outw, outh, outd, outc, a.elemsize)
            || output_blob.allocator != allocator || output_blob.gpu_data == a.gpu_data || output_blob.gpu_data == b.gpu_data)
    {
        CudaMat output;
        if (outdims == 1)
            output.create(outw, a.elemsize, allocator);
        if (outdims == 2)
            output.create(outw, outh, a.elemsize, allocator);
        if (outdims == 3)
            output.create(outw, outh, outc, a.elemsize, allocator);
        if (outdims == 4)
            output.create(outw, outh, outd, outc, a.elemsize, allocator);

        if (output.empty())
        {
            NCNN_LOGE("  *  CUDA BinaryOp forward failed  output allocation failed for w=%d,h=%d,d=%d,c=%d,dims=%d", outw, outh, outd, outc, outdims);
            return -100;
        }

        output_blob = output;
    }

    if (a.elemsize == 2u)
        return binaryop_dispatch16(a, &b, output_blob, 0.f, op_type, ashape, bshape, opt);

    if (op_type == BinaryOp::Operation_ADD)
        return binaryop_launch_fp32<BinaryOp::Operation_ADD>(a, b, output_blob, ashape, bshape, outw, outh, outd, outc, output_size);

    return binaryop_launch_fp32<BinaryOp::Operation_MUL>(a, b, output_blob, ashape, bshape, outw, outh, outd, outc, output_size);
}

int binaryop_cuda_inplace(CudaMat& input_blob, float b, int op_type, const Option& opt)
{
    if (input_blob.empty() || input_blob.gpu_data == nullptr || (input_blob.elemsize != 4u && input_blob.elemsize != 2u))
        return -100;

    if (op_type != BinaryOp::Operation_ADD && op_type != BinaryOp::Operation_MUL && op_type != BinaryOp::Operation_DIV)
        return -100;

    if (input_blob.elemsize == 2u)
        return binaryop_dispatch16(input_blob, nullptr, input_blob, b, op_type, {}, {}, opt);

    const int size = input_blob.total();
    if (size == 0)
        return 0;

    const int blocks = binaryop_launch_threads((size + 3) / 4);
    if (op_type == BinaryOp::Operation_ADD)
        binaryop_scalar_fp32_kernel<BinaryOp::Operation_ADD><<<blocks, 256>>>(static_cast<float*>(input_blob.gpu_data), b, size);
    else if (op_type == BinaryOp::Operation_DIV)
        binaryop_scalar_fp32_kernel<BinaryOp::Operation_DIV><<<blocks, 256>>>(static_cast<float*>(input_blob.gpu_data), b, size);
    else
        binaryop_scalar_fp32_kernel<BinaryOp::Operation_MUL><<<blocks, 256>>>(static_cast<float*>(input_blob.gpu_data), b, size);

    return binaryop_check_launch("inplace");
}

} // namespace ncnn

#endif // NCNN_CUDA
