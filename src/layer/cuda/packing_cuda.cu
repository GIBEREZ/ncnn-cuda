// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "packing_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace ncnn {

static int packing_check_launch()
{
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Packing forward failed  kernel launch failed  %s", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

template<int DIMS, typename Vec4, typename T>
__global__ void packing_pack1to4_kernel(const T* __restrict__ bottom,
                                        T* __restrict__ top,
                                        int w,
                                        int spatial_size,
                                        size_t in_cstep,
                                        size_t out_cstep,
                                        int total)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    if (DIMS == 1)
    {
        const Vec4 v = {bottom[index * 4 + 0], bottom[index * 4 + 1], bottom[index * 4 + 2], bottom[index * 4 + 3]};
        *reinterpret_cast<Vec4*>(top + (size_t)index * 4) = v;
        return;
    }

    if (DIMS == 2)
    {
        const int y = index / w;
        const int x = index - y * w;
        const Vec4 v = {bottom[(size_t)(y * 4 + 0) * w + x],
                        bottom[(size_t)(y * 4 + 1) * w + x],
                        bottom[(size_t)(y * 4 + 2) * w + x],
                        bottom[(size_t)(y * 4 + 3) * w + x]};
        *reinterpret_cast<Vec4*>(top + ((size_t)y * w + x) * 4) = v;
        return;
    }

    const int q = index / spatial_size;
    const int spatial = index - q * spatial_size;
    const Vec4 v = {bottom[(size_t)(q * 4 + 0) * in_cstep + spatial],
                    bottom[(size_t)(q * 4 + 1) * in_cstep + spatial],
                    bottom[(size_t)(q * 4 + 2) * in_cstep + spatial],
                    bottom[(size_t)(q * 4 + 3) * in_cstep + spatial]};
    *reinterpret_cast<Vec4*>(top + ((size_t)q * out_cstep + spatial) * 4) = v;
}

template<int DIMS, typename Vec4, typename T>
__global__ void packing_pack4to1_kernel(const T* __restrict__ bottom,
                                        T* __restrict__ top,
                                        int w,
                                        int spatial_size,
                                        size_t in_cstep,
                                        size_t out_cstep,
                                        int total)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    if (DIMS == 1)
    {
        const Vec4 v = *reinterpret_cast<const Vec4*>(bottom + (size_t)index * 4);
        top[index * 4 + 0] = v.x;
        top[index * 4 + 1] = v.y;
        top[index * 4 + 2] = v.z;
        top[index * 4 + 3] = v.w;
        return;
    }

    if (DIMS == 2)
    {
        const int chunks = (w + 3) / 4;
        const int y = index / chunks;
        const int x_begin = (index - y * chunks) * 4;
        if (w % 4 == 0 && x_begin + 3 < w)
        {
            const Vec4 v0 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)y * w + x_begin + 0) * 4);
            const Vec4 v1 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)y * w + x_begin + 1) * 4);
            const Vec4 v2 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)y * w + x_begin + 2) * 4);
            const Vec4 v3 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)y * w + x_begin + 3) * 4);

            *reinterpret_cast<Vec4*>(top + (size_t)(y * 4 + 0) * w + x_begin) = Vec4{v0.x, v1.x, v2.x, v3.x};
            *reinterpret_cast<Vec4*>(top + (size_t)(y * 4 + 1) * w + x_begin) = Vec4{v0.y, v1.y, v2.y, v3.y};
            *reinterpret_cast<Vec4*>(top + (size_t)(y * 4 + 2) * w + x_begin) = Vec4{v0.z, v1.z, v2.z, v3.z};
            *reinterpret_cast<Vec4*>(top + (size_t)(y * 4 + 3) * w + x_begin) = Vec4{v0.w, v1.w, v2.w, v3.w};
            return;
        }

        Vec4 v[4];
        int valid = 0;
        for (int i = 0; i < 4 && x_begin + i < w; i++, valid++)
            v[i] = *reinterpret_cast<const Vec4*>(bottom + ((size_t)y * w + x_begin + i) * 4);
        for (int i = 0; i < valid; i++)
        {
            const int x = x_begin + i;
            top[(size_t)(y * 4 + 0) * w + x] = v[i].x;
            top[(size_t)(y * 4 + 1) * w + x] = v[i].y;
            top[(size_t)(y * 4 + 2) * w + x] = v[i].z;
            top[(size_t)(y * 4 + 3) * w + x] = v[i].w;
        }
        return;
    }

    const int chunks = (spatial_size + 3) / 4;
    const int q = index / chunks;
    const int spatial_begin = (index - q * chunks) * 4;
    if (spatial_begin + 3 < spatial_size)
    {
        const Vec4 v0 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 0) * 4);
        const Vec4 v1 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 1) * 4);
        const Vec4 v2 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 2) * 4);
        const Vec4 v3 = *reinterpret_cast<const Vec4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 3) * 4);

        *reinterpret_cast<Vec4*>(top + (size_t)(q * 4 + 0) * out_cstep + spatial_begin) = Vec4{v0.x, v1.x, v2.x, v3.x};
        *reinterpret_cast<Vec4*>(top + (size_t)(q * 4 + 1) * out_cstep + spatial_begin) = Vec4{v0.y, v1.y, v2.y, v3.y};
        *reinterpret_cast<Vec4*>(top + (size_t)(q * 4 + 2) * out_cstep + spatial_begin) = Vec4{v0.z, v1.z, v2.z, v3.z};
        *reinterpret_cast<Vec4*>(top + (size_t)(q * 4 + 3) * out_cstep + spatial_begin) = Vec4{v0.w, v1.w, v2.w, v3.w};
        return;
    }

    Vec4 v[4];
    int valid = 0;
    for (int i = 0; i < 4 && spatial_begin + i < spatial_size; i++, valid++)
        v[i] = *reinterpret_cast<const Vec4*>(bottom + ((size_t)q * in_cstep + spatial_begin + i) * 4);
    for (int i = 0; i < valid; i++)
    {
        const int spatial = spatial_begin + i;
        top[(size_t)(q * 4 + 0) * out_cstep + spatial] = v[i].x;
        top[(size_t)(q * 4 + 1) * out_cstep + spatial] = v[i].y;
        top[(size_t)(q * 4 + 2) * out_cstep + spatial] = v[i].z;
        top[(size_t)(q * 4 + 3) * out_cstep + spatial] = v[i].w;
    }
}

// A grid row covers two pack4 channels (or matrix rows) and one pack8
// channel. Adjacent threads handle opposite halves of the same pack8.
template<typename Vec4>
__global__ void packing_repack4_kernel(const Vec4* __restrict__ bottom, Vec4* __restrict__ top,
                                       unsigned int spatial, size_t stride4, size_t stride8, bool to_pack8)
{
    const unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((i >> 1) >= spatial)
        return;

    const size_t index4 = (blockIdx.y * 2 + (i & 1)) * stride4 + (i >> 1);
    const size_t index8 = blockIdx.y * (stride8 * 2) + i;
    if (to_pack8)
        top[index8] = bottom[index4];
    else
        top[index4] = bottom[index8];
}

// One thread handles all eight lanes at one spatial position. Consecutive
// threads access contiguous bytes on the scalar side and aligned 64-bit
// words on the packed side. Padded groups stay on the general path.
struct alignas(8) PackingBytes8
{
    unsigned char lane[8];
};

template<bool TO_PACK8>
static __global__ void packing_int8_eight_kernel(const unsigned char* __restrict__ bottom,
                                                unsigned char* __restrict__ top,
                                                unsigned spatial, size_t stride1, size_t stride8)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= spatial)
        return;

    const size_t first = (size_t)blockIdx.y * 8 * stride1 + i;
    const size_t packed = blockIdx.y * stride8 + i;
    PackingBytes8 v;
    if constexpr (TO_PACK8)
    {
#pragma unroll
        for (int k = 0; k < 8; ++k)
            v.lane[k] = bottom[first + k * stride1];
        reinterpret_cast<PackingBytes8*>(top)[packed] = v;
    }
    else
    {
        v = reinterpret_cast<const PackingBytes8*>(bottom)[packed];
#pragma unroll
        for (int k = 0; k < 8; ++k)
            top[first + k * stride1] = v.lane[k];
    }
}

template<int DIMS, typename T>
__global__ void packing_generic_kernel(const T* __restrict__ bottom,
                                       T* __restrict__ top,
                                       int w,
                                       int h,
                                       int d,
                                       int in_channels,
                                       int in_elempack,
                                       int out_elempack,
                                       size_t in_cstep,
                                       size_t out_cstep,
                                       size_t total_scalars)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total_scalars)
        return;

    const int lane = (int)(index % out_elempack);
    const size_t outer = index / out_elempack;

    if (DIMS == 1)
    {
        const size_t source = outer * out_elempack + lane;
        const size_t input_size = (size_t)w * in_elempack;
        if (source < input_size)
            top[source] = bottom[source];
        return;
    }

    if (DIMS == 2)
    {
        const int out_y = (int)(outer / w);
        const int x = (int)(outer - (size_t)out_y * w);
        const int source_y = out_y * out_elempack + lane;
        if (source_y >= h * in_elempack)
            return;

        const int packed_y = source_y / in_elempack;
        const int source_lane = source_y - packed_y * in_elempack;
        top[((size_t)out_y * w + x) * out_elempack + lane] =
            bottom[((size_t)packed_y * w + x) * in_elempack + source_lane];
        return;
    }

    const int out_q = (int)(outer / (w * h * d));
    const int spatial = (int)(outer - (size_t)out_q * w * h * d);
    if (spatial >= w * h * d)
        return;

    const int source_q = out_q * out_elempack + lane;
    if (source_q >= in_channels * in_elempack)
        return;

    const int packed_q = source_q / in_elempack;
    const int source_lane = source_q - packed_q * in_elempack;
    top[((size_t)out_q * out_cstep + spatial) * out_elempack + lane] =
        bottom[((size_t)packed_q * in_cstep + spatial) * in_elempack + source_lane];
}

template<typename T, typename Vec4>
static int launch_packing(const CudaMat& input_blob, CudaMat& output_blob, int in_elempack, int out_elempack, cudaStream_t stream)
{
    const int dims = input_blob.dims;
    const int w = input_blob.w;
    const int h = input_blob.dims >= 2 ? input_blob.h : 1;
    const int d = input_blob.dims == 4 ? input_blob.d : 1;
    const int channels = input_blob.dims >= 3 ? input_blob.c : 1;
    const int threads_per_block = 256;

    const T* bottom = static_cast<const T*>(input_blob.gpu_data);
    T* top = static_cast<T*>(output_blob.gpu_data);

    const bool pack1to4 = in_elempack == 1 && out_elempack == 4
                          && ((dims == 1 && input_blob.w % 4 == 0)
                              || (dims == 2 && input_blob.h % 4 == 0)
                              || ((dims == 3 || dims == 4) && input_blob.c % 4 == 0));

    if (pack1to4)
    {
        int total = 0;
        if (dims == 1)
            total = output_blob.w;
        if (dims == 2)
            total = output_blob.w * output_blob.h;
        if (dims == 3 || dims == 4)
            total = output_blob.c * w * h * d;

        const int blocks_per_grid = (total - 1) / threads_per_block + 1;
        if (dims == 1)
            packing_pack1to4_kernel<1, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
        if (dims == 2)
            packing_pack1to4_kernel<2, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
        if (dims == 3)
            packing_pack1to4_kernel<3, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
        if (dims == 4)
            packing_pack1to4_kernel<4, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
    }
    // The start of a borrowed pack4 view and the pack1 channel stride
    // must both permit the vector accesses used by the unpack kernel.
    else if (in_elempack == 4 && out_elempack == 1 && reinterpret_cast<uintptr_t>(bottom) % alignof(Vec4) == 0
             && (dims < 3 || output_blob.cstep % 4 == 0))
    {
        int total = 0;
        if (dims == 1)
            total = input_blob.w;
        if (dims == 2)
            total = ((input_blob.w + 3) / 4) * input_blob.h;
        if (dims == 3 || dims == 4)
            total = input_blob.c * ((w * h * d + 3) / 4);

        const int blocks_per_grid = (total - 1) / threads_per_block + 1;
        if (dims == 1)
            packing_pack4to1_kernel<1, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w, input_blob.cstep, output_blob.cstep, total);
        if (dims == 2)
            packing_pack4to1_kernel<2, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w * h, input_blob.cstep, output_blob.cstep, total);
        if (dims == 3)
            packing_pack4to1_kernel<3, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
        if (dims == 4)
            packing_pack4to1_kernel<4, Vec4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
    }
    else
    {
        const int spatial_size = w * h * d;
        if constexpr (sizeof(T) == 1)
        {
            if (dims >= 2 && ((in_elempack == 1 && out_elempack == 8) || (in_elempack == 8 && out_elempack == 1)))
            {
                const bool to_pack8 = out_elempack == 8;
                const CudaMat& pack1 = to_pack8 ? input_blob : output_blob;
                const CudaMat& pack8 = to_pack8 ? output_blob : input_blob;
                const int extent = dims == 2 ? pack1.h : pack1.c;
                const int spatial = dims == 2 ? w : spatial_size;
                if (extent % 8 == 0 && extent / 8 <= 65535
                    && (pack8.refcount || (uintptr_t)pack8.gpu_data % alignof(PackingBytes8) == 0))
                {
                    const size_t stride1 = dims == 2 ? spatial : pack1.cstep;
                    const size_t stride8 = dims == 2 ? spatial : pack8.cstep;
                    const dim3 blocks_per_grid((spatial - 1) / threads_per_block + 1, extent / 8);
                    if (to_pack8)
                        packing_int8_eight_kernel<true><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, spatial, stride1, stride8);
                    else
                        packing_int8_eight_kernel<false><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, spatial, stride1, stride8);
                    return packing_check_launch();
                }
            }
        }
        if (dims >= 2 && ((in_elempack == 4 && out_elempack == 8) || (in_elempack == 8 && out_elempack == 4)))
        {
            const bool to_pack8 = out_elempack == 8;
            const CudaMat& pack4 = to_pack8 ? input_blob : output_blob;
            const CudaMat& pack8 = to_pack8 ? output_blob : input_blob;
            const int extent4 = dims == 2 ? pack4.h : pack4.c;
            const int spatial = dims == 2 ? w : spatial_size;
            // Keep short rows, small jobs and partial pairs on the scalar path.
            if (spatial >= threads_per_block && extent4 * spatial >= 16 * threads_per_block
                && extent4 % 2 == 0 && extent4 / 2 <= 65535
                && reinterpret_cast<uintptr_t>(bottom) % alignof(Vec4) == 0)
            {
                const size_t stride4 = dims == 2 ? spatial : pack4.cstep;
                const size_t stride8 = dims == 2 ? spatial : pack8.cstep;
                const dim3 blocks_per_grid((spatial * 2 - 1) / threads_per_block + 1, extent4 / 2);
                packing_repack4_kernel<<<blocks_per_grid, threads_per_block, 0, stream>>>(
                    reinterpret_cast<const Vec4*>(bottom), reinterpret_cast<Vec4*>(top),
                    spatial, stride4, stride8, to_pack8);
                return packing_check_launch();
            }
        }

        size_t total_units = 0;
        if (dims == 1)
            total_units = (size_t)output_blob.w;
        if (dims == 2)
            total_units = (size_t)output_blob.w * output_blob.h;
        if (dims == 3 || dims == 4)
            total_units = (size_t)output_blob.c * spatial_size;
        const size_t total_scalars = total_units * out_elempack;
        const dim3 blocks_per_grid((unsigned int)((total_scalars + threads_per_block - 1) / threads_per_block), 1, 1);

        if (dims == 1)
            packing_generic_kernel<1><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
        if (dims == 2)
            packing_generic_kernel<2><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
        if (dims == 3)
            packing_generic_kernel<3><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
        if (dims == 4)
            packing_generic_kernel<4><<<blocks_per_grid, threads_per_block, 0, stream>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
    }

    return packing_check_launch();
}

// Match the scalar CPU Cast rounding, including ties and underflow to signed zero.
static __device__ unsigned short packing_float16(float value)
{
    const unsigned int bits = __float_as_uint(value);
    const unsigned int magnitude = bits & 0x7fffffffu;
    const unsigned short sign = (unsigned short)((bits >> 16) & 0x8000u);
    if (magnitude < 0x38800000u) // below the smallest normal FP16
        return sign;
    if (magnitude >= 0x47800000u) // overflow, infinity or NaN
        return sign | (magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u);
    return sign | (unsigned short)((magnitude - (112u << 23) + 0x1000u) >> 13);
}

template<int from, int to>
__global__ void packing_cast_kernel(const void* input, void* output, size_t count, int spatial,
                                    int in_pack, int out_pack, size_t in_stride, size_t out_stride)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count)
        return;

    // The packed axis is width for vectors, rows for matrices and channels otherwise.
    // Equal packs with contiguous channels (including rank 1 and 2) need no remap.
    size_t src = i;
    size_t dst = i;
    if (in_pack != out_pack)
    {
        const size_t lane = i / spatial;
        const size_t pos = i % spatial;
        src = (lane / in_pack * in_stride + pos) * in_pack + lane % in_pack;
        dst = (lane / out_pack * out_stride + pos) * out_pack + lane % out_pack;
    }
    else if (in_stride != spatial || out_stride != spatial)
    {
        const size_t q = i / ((size_t)spatial * in_pack);
        src += q * (in_stride - spatial) * in_pack;
        dst += q * (out_stride - spatial) * out_pack;
    }

    float value;
    if constexpr (from == 1)
        value = static_cast<const float*>(input)[src];
    else if constexpr (from == 2)
    {
        // __half2float canonicalizes NaNs. CPU Cast retains their sign and payload.
        const unsigned int bits = static_cast<const unsigned short*>(input)[src];
        value = (bits & 0x7fffu) > 0x7c00u
                    ? __uint_as_float(((bits & 0x8000u) << 16) | 0x7f800000u | ((bits & 0x3ffu) << 13))
                    : __half2float(__ushort_as_half((unsigned short)bits));
    }
    else
        value = __uint_as_float((unsigned int)static_cast<const unsigned short*>(input)[src] << 16);

    if constexpr (to == 1)
        static_cast<float*>(output)[dst] = value;
    else if constexpr (to == 2)
        static_cast<unsigned short*>(output)[dst] = packing_float16(value);
    else
        static_cast<unsigned short*>(output)[dst] = (unsigned short)((__float_as_uint(value) + 0x8000u) >> 16);
}

template<int from, int to>
static int launch_packing_cast(const CudaMat& input_blob, CudaMat& output_blob, int in_elempack, int out_elempack, cudaStream_t stream)
{
    const int dims = input_blob.dims;
    const int spatial = dims == 1 ? 1 : dims == 2 ? input_blob.w : input_blob.w * input_blob.h * input_blob.d;
    const size_t in_stride = input_blob.c == 1 ? spatial : input_blob.cstep;
    const size_t out_stride = output_blob.c == 1 ? spatial : output_blob.cstep;
    const size_t count = (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.c * in_elempack;
    const int threads_per_block = 256;
    const int blocks_per_grid = (int)((count + threads_per_block - 1) / threads_per_block);
    packing_cast_kernel<from, to><<<blocks_per_grid, threads_per_block, 0, stream>>>(
        input_blob.gpu_data, output_blob.gpu_data, count, spatial, in_elempack, out_elempack, in_stride, out_stride);
    return packing_check_launch();
}

int packing_cuda(const CudaMat& input_blob, CudaMat& output_blob, int in_elempack, int out_elempack, int type_from, int type_to, CudaCompute& cmd, const Option& opt)
{
    cudaStream_t stream = nullptr;
    const int ret = cmd.get_stream(stream);
    if (ret != 0)
    {
        NCNN_LOGE("  *  CUDA Packing forward failed  get_stream returned %d", ret);
        return ret;
    }

    if (type_from == 1 && type_to == 5)
        return launch_packing_cast<1, 5>(input_blob, output_blob, in_elempack, out_elempack, stream);
    if (type_from == 5 && type_to == 1)
        return launch_packing_cast<5, 1>(input_blob, output_blob, in_elempack, out_elempack, stream);
    if (type_from == 1 && type_to == 2)
        return launch_packing_cast<1, 2>(input_blob, output_blob, in_elempack, out_elempack, stream);
    if (type_from == 2 && type_to == 1)
        return launch_packing_cast<2, 1>(input_blob, output_blob, in_elempack, out_elempack, stream);
    if (type_from == 2 && type_to == 5)
        return launch_packing_cast<2, 5>(input_blob, output_blob, in_elempack, out_elempack, stream);
    if (type_from == 5 && type_to == 2)
        return launch_packing_cast<5, 2>(input_blob, output_blob, in_elempack, out_elempack, stream);
    if (type_from != type_to)
    {
        NCNN_LOGE("  *  CUDA Packing forward failed  unsupported conversion %d to %d", type_from, type_to);
        return -1;
    }

    if (input_blob.elemsize == (size_t)in_elempack)
        return launch_packing<unsigned char, uchar4>(input_blob, output_blob, in_elempack, out_elempack, stream);
    if (input_blob.elemsize == (size_t)in_elempack * 2u)
        return launch_packing<unsigned short, ushort4>(input_blob, output_blob, in_elempack, out_elempack, stream);

    return launch_packing<float, float4>(input_blob, output_blob, in_elempack, out_elempack, stream);
}

} // namespace ncnn

#endif // NCNN_CUDA
