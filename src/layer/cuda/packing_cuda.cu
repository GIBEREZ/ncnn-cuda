// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "packing_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>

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

template<int DIMS>
__global__ void packing_pack1to4_kernel(const float* __restrict__ bottom,
                                        float* __restrict__ top,
                                        int w,
                                        size_t in_cstep,
                                        size_t out_cstep,
                                        int total)
{
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    if (DIMS == 1)
    {
        const float4 v = make_float4(bottom[index * 4 + 0], bottom[index * 4 + 1], bottom[index * 4 + 2], bottom[index * 4 + 3]);
        *reinterpret_cast<float4*>(top + (size_t)index * 4) = v;
        return;
    }

    if (DIMS == 2)
    {
        const int y = index / w;
        const int x = index - y * w;
        const float4 v = make_float4(bottom[(size_t)(y * 4 + 0) * w + x],
                                     bottom[(size_t)(y * 4 + 1) * w + x],
                                     bottom[(size_t)(y * 4 + 2) * w + x],
                                     bottom[(size_t)(y * 4 + 3) * w + x]);
        *reinterpret_cast<float4*>(top + ((size_t)y * w + x) * 4) = v;
        return;
    }

    const int q = (int)(index / out_cstep);
    const int spatial = (int)(index - (size_t)q * out_cstep);
    const float4 v = make_float4(bottom[(size_t)(q * 4 + 0) * in_cstep + spatial],
                                 bottom[(size_t)(q * 4 + 1) * in_cstep + spatial],
                                 bottom[(size_t)(q * 4 + 2) * in_cstep + spatial],
                                 bottom[(size_t)(q * 4 + 3) * in_cstep + spatial]);
    *reinterpret_cast<float4*>(top + ((size_t)q * out_cstep + spatial) * 4) = v;
}

template<int DIMS>
__global__ void packing_pack4to1_kernel(const float* __restrict__ bottom,
                                        float* __restrict__ top,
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
        const float4 v = *reinterpret_cast<const float4*>(bottom + (size_t)index * 4);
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
            const float4 v0 = *reinterpret_cast<const float4*>(bottom + ((size_t)y * w + x_begin + 0) * 4);
            const float4 v1 = *reinterpret_cast<const float4*>(bottom + ((size_t)y * w + x_begin + 1) * 4);
            const float4 v2 = *reinterpret_cast<const float4*>(bottom + ((size_t)y * w + x_begin + 2) * 4);
            const float4 v3 = *reinterpret_cast<const float4*>(bottom + ((size_t)y * w + x_begin + 3) * 4);

            *reinterpret_cast<float4*>(top + (size_t)(y * 4 + 0) * w + x_begin) = make_float4(v0.x, v1.x, v2.x, v3.x);
            *reinterpret_cast<float4*>(top + (size_t)(y * 4 + 1) * w + x_begin) = make_float4(v0.y, v1.y, v2.y, v3.y);
            *reinterpret_cast<float4*>(top + (size_t)(y * 4 + 2) * w + x_begin) = make_float4(v0.z, v1.z, v2.z, v3.z);
            *reinterpret_cast<float4*>(top + (size_t)(y * 4 + 3) * w + x_begin) = make_float4(v0.w, v1.w, v2.w, v3.w);
            return;
        }

        float4 v[4];
        int valid = 0;
        for (int i = 0; i < 4 && x_begin + i < w; i++, valid++)
            v[i] = *reinterpret_cast<const float4*>(bottom + ((size_t)y * w + x_begin + i) * 4);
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
        const float4 v0 = *reinterpret_cast<const float4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 0) * 4);
        const float4 v1 = *reinterpret_cast<const float4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 1) * 4);
        const float4 v2 = *reinterpret_cast<const float4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 2) * 4);
        const float4 v3 = *reinterpret_cast<const float4*>(bottom + ((size_t)q * in_cstep + spatial_begin + 3) * 4);

        *reinterpret_cast<float4*>(top + (size_t)(q * 4 + 0) * out_cstep + spatial_begin) = make_float4(v0.x, v1.x, v2.x, v3.x);
        *reinterpret_cast<float4*>(top + (size_t)(q * 4 + 1) * out_cstep + spatial_begin) = make_float4(v0.y, v1.y, v2.y, v3.y);
        *reinterpret_cast<float4*>(top + (size_t)(q * 4 + 2) * out_cstep + spatial_begin) = make_float4(v0.z, v1.z, v2.z, v3.z);
        *reinterpret_cast<float4*>(top + (size_t)(q * 4 + 3) * out_cstep + spatial_begin) = make_float4(v0.w, v1.w, v2.w, v3.w);
        return;
    }

    float4 v[4];
    int valid = 0;
    for (int i = 0; i < 4 && spatial_begin + i < spatial_size; i++, valid++)
        v[i] = *reinterpret_cast<const float4*>(bottom + ((size_t)q * in_cstep + spatial_begin + i) * 4);
    for (int i = 0; i < valid; i++)
    {
        const int spatial = spatial_begin + i;
        top[(size_t)(q * 4 + 0) * out_cstep + spatial] = v[i].x;
        top[(size_t)(q * 4 + 1) * out_cstep + spatial] = v[i].y;
        top[(size_t)(q * 4 + 2) * out_cstep + spatial] = v[i].z;
        top[(size_t)(q * 4 + 3) * out_cstep + spatial] = v[i].w;
    }
}

template<int DIMS>
__global__ void packing_generic_kernel(const float* __restrict__ bottom,
                                       float* __restrict__ top,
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

static int launch_packing(const CudaMat& input_blob, CudaMat& output_blob, int in_elempack, int out_elempack)
{
    const int dims = input_blob.dims;
    const int w = input_blob.w;
    const int h = input_blob.dims >= 2 ? input_blob.h : 1;
    const int d = input_blob.dims == 4 ? input_blob.d : 1;
    const int channels = input_blob.dims >= 3 ? input_blob.c : 1;
    const int block_size = 256;

    const float* bottom = static_cast<const float*>(input_blob.gpu_data);
    float* top = static_cast<float*>(output_blob.gpu_data);

    const bool pack1to4 = in_elempack == 1 && out_elempack == 4
                          && ((dims == 1 && input_blob.w % 4 == 0)
                              || (dims == 2 && input_blob.h % 4 == 0)
                              || ((dims == 3 || dims == 4) && input_blob.c % 4 == 0));
    const bool pack4to1 = in_elempack == 4 && out_elempack == 1;

    if (pack1to4)
    {
        int total = 0;
        if (dims == 1)
            total = output_blob.w;
        if (dims == 2)
            total = output_blob.w * output_blob.h;
        if (dims == 3 || dims == 4)
            total = output_blob.c * (int)output_blob.cstep;

        const int grid_size = (total + block_size - 1) / block_size;
        if (dims == 1)
            packing_pack1to4_kernel<1><<<grid_size, block_size>>>(bottom, top, w, input_blob.cstep, output_blob.cstep, total);
        if (dims == 2)
            packing_pack1to4_kernel<2><<<grid_size, block_size>>>(bottom, top, w, input_blob.cstep, output_blob.cstep, total);
        if (dims == 3)
            packing_pack1to4_kernel<3><<<grid_size, block_size>>>(bottom, top, w, input_blob.cstep, output_blob.cstep, total);
        if (dims == 4)
            packing_pack1to4_kernel<4><<<grid_size, block_size>>>(bottom, top, w, input_blob.cstep, output_blob.cstep, total);
    }
    else if (pack4to1)
    {
        int total = 0;
        if (dims == 1)
            total = input_blob.w;
        if (dims == 2)
            total = ((input_blob.w + 3) / 4) * input_blob.h;
        if (dims == 3 || dims == 4)
            total = input_blob.c * ((w * h * d + 3) / 4);

        const int grid_size = (total + block_size - 1) / block_size;
        if (dims == 1)
            packing_pack4to1_kernel<1><<<grid_size, block_size>>>(bottom, top, w, w, input_blob.cstep, output_blob.cstep, total);
        if (dims == 2)
            packing_pack4to1_kernel<2><<<grid_size, block_size>>>(bottom, top, w, w * h, input_blob.cstep, output_blob.cstep, total);
        if (dims == 3)
            packing_pack4to1_kernel<3><<<grid_size, block_size>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
        if (dims == 4)
            packing_pack4to1_kernel<4><<<grid_size, block_size>>>(bottom, top, w, w * h * d, input_blob.cstep, output_blob.cstep, total);
    }
    else
    {
        const int spatial_size = w * h * d;
        size_t total_units = 0;
        if (dims == 1)
            total_units = (size_t)output_blob.w;
        if (dims == 2)
            total_units = (size_t)output_blob.w * output_blob.h;
        if (dims == 3 || dims == 4)
            total_units = (size_t)output_blob.c * spatial_size;
        const size_t total_scalars = total_units * out_elempack;
        const dim3 grid_size((unsigned int)((total_scalars + block_size - 1) / block_size), 1, 1);

        if (dims == 1)
            packing_generic_kernel<1><<<grid_size, block_size>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
        if (dims == 2)
            packing_generic_kernel<2><<<grid_size, block_size>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
        if (dims == 3)
            packing_generic_kernel<3><<<grid_size, block_size>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
        if (dims == 4)
            packing_generic_kernel<4><<<grid_size, block_size>>>(bottom, top, w, h, d, channels, in_elempack, out_elempack, input_blob.cstep, output_blob.cstep, total_scalars);
    }

    return packing_check_launch();
}

int packing_cuda(const CudaMat& input_blob, CudaMat& output_blob, int out_elempack, bool use_padding)
{
    if (input_blob.empty() || input_blob.gpu_data == nullptr)
        return -100;
    if (input_blob.elemsize % 4u != 0)
        return -1;

    const int in_elempack = (int)(input_blob.elemsize / 4u);
    if (in_elempack < 1 || out_elempack < 1)
        return -1;

    if (in_elempack == out_elempack)
    {
        output_blob = input_blob;
        return 0;
    }

    const int dims = input_blob.dims;
    if (!use_padding)
    {
        if (dims == 1 && input_blob.w * in_elempack % out_elempack != 0)
        {
            output_blob = input_blob;
            return 0;
        }
        if (dims == 2 && input_blob.h * in_elempack % out_elempack != 0)
        {
            output_blob = input_blob;
            return 0;
        }
        if ((dims == 3 || dims == 4) && input_blob.c * in_elempack % out_elempack != 0)
        {
            output_blob = input_blob;
            return 0;
        }
    }

    const size_t out_elemsize = (size_t)out_elempack * 4u;
    const int outc = (dims == 3 || dims == 4) ? (input_blob.c * in_elempack + out_elempack - 1) / out_elempack : input_blob.c;

    if (dims == 1)
    {
        const int outw = (input_blob.w * in_elempack + out_elempack - 1) / out_elempack;
        if (output_blob.dims != 1 || output_blob.w != outw || output_blob.elemsize != out_elemsize || output_blob.gpu_data == input_blob.gpu_data)
            output_blob.create(outw, out_elemsize);
    }
    if (dims == 2)
    {
        const int outh = (input_blob.h * in_elempack + out_elempack - 1) / out_elempack;
        if (output_blob.dims != 2 || output_blob.w != input_blob.w || output_blob.h != outh
            || output_blob.elemsize != out_elemsize || output_blob.gpu_data == input_blob.gpu_data)
            output_blob.create(input_blob.w, outh, out_elemsize);
    }
    if (dims == 3)
    {
        if (output_blob.dims != 3 || output_blob.w != input_blob.w || output_blob.h != input_blob.h || output_blob.c != outc
            || output_blob.elemsize != out_elemsize || output_blob.gpu_data == input_blob.gpu_data)
            output_blob.create(input_blob.w, input_blob.h, outc, out_elemsize);
    }
    if (dims == 4)
    {
        if (output_blob.dims != 4 || output_blob.w != input_blob.w || output_blob.h != input_blob.h || output_blob.d != input_blob.d
            || output_blob.c != outc || output_blob.elemsize != out_elemsize || output_blob.gpu_data == input_blob.gpu_data)
            output_blob.create(input_blob.w, input_blob.h, input_blob.d, outc, out_elemsize);
    }

    if (dims < 1 || dims > 4 || output_blob.empty())
        return -100;

    return launch_packing(input_blob, output_blob, in_elempack, out_elempack);
}

} // namespace ncnn

#endif // NCNN_CUDA
