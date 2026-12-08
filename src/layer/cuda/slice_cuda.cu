// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "slice_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime.h>
#include <stdint.h>

namespace ncnn {

static __global__ void slice_channel_pair_kernel(const uint4* src, uint4* first, uint4* second, unsigned split, unsigned total)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < split)
        first[i] = src[i];
    else if (i < total)
        second[i - split] = src[i];
}

int slice_cuda_channel_pair(const CudaMat& input, CudaMat& first, CudaMat& second)
{
    const size_t pitch = input.cstep * input.elemsize;
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(input.gpu_data) | reinterpret_cast<uintptr_t>(first.gpu_data)
                                | reinterpret_cast<uintptr_t>(second.gpu_data) | pitch;
    if ((alignment & 15) == 0 && input.cstep == first.cstep && input.cstep == second.cstep)
    {
        const unsigned split = (unsigned)(pitch / 16 * first.c);
        const unsigned total = (unsigned)(pitch / 16 * (first.c + second.c));
        slice_channel_pair_kernel<<<1 + (total - 1) / 256, 256>>>(static_cast<const uint4*>(input.gpu_data),
            static_cast<uint4*>(first.gpu_data), static_cast<uint4*>(second.gpu_data), split, total);
        return cudaGetLastError();
    }

    const size_t width = (size_t)input.w * input.h * input.d * input.elemsize;
    const cudaError_t err = cudaMemcpy2DAsync(first.gpu_data, first.cstep * first.elemsize, input.gpu_data, pitch,
                                               width, first.c, cudaMemcpyDeviceToDevice);
    if (err != cudaSuccess)
        return err;

    const unsigned char* src = static_cast<const unsigned char*>(input.gpu_data) + first.c * pitch;
    return cudaMemcpy2DAsync(second.gpu_data, second.cstep * second.elemsize, src, pitch, width, second.c, cudaMemcpyDeviceToDevice);
}

template<typename Word>
__global__ void slice_cuda_copy_generic_kernel(const Word* __restrict__ bottom_blob,
                                               Word* __restrict__ top_blob,
                                               int dims,
                                               int axis,
                                               int in_w,
                                               int in_h,
                                               size_t in_cstep,
                                               int out_w,
                                               int out_h,
                                               int out_d,
                                               int out_c,
                                               size_t out_cstep,
                                               int offset,
                                               size_t total)
{
    const size_t index = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= total)
        return;

    size_t remainder = index;
    const int ow = (int)(remainder % out_w);
    remainder /= out_w;
    const int oh = (int)(remainder % out_h);
    remainder /= out_h;
    const int od = (int)(remainder % out_d);
    const int oc = (int)(remainder / out_d);

    int iw = ow;
    int ih = oh;
    int id = od;
    int ic = oc;

    if (dims == 2)
    {
        if (axis == 0)
            ih += offset;
        else
            iw += offset;
    }
    else if (dims == 3)
    {
        if (axis == 0)
            ic += offset;
        else if (axis == 1)
            ih += offset;
        else
            iw += offset;
    }
    else
    {
        if (axis == 0)
            ic += offset;
        else if (axis == 1)
            id += offset;
        else if (axis == 2)
            ih += offset;
        else
            iw += offset;
    }

    const size_t input_index = (size_t)ic * in_cstep + (size_t)id * in_h * in_w + (size_t)ih * in_w + iw;
    const size_t output_index = (size_t)oc * out_cstep + (size_t)od * out_h * out_w + (size_t)oh * out_w + ow;
    top_blob[output_index] = bottom_blob[input_index];
}

template<typename Word>
static int copy_slice(const CudaMat& bottom_blob, CudaMat& top_blob, int dims, int axis, int offset)
{
    const size_t total = (size_t)top_blob.w * top_blob.h * top_blob.d * top_blob.c;
    if (total == 0)
        return 0;

    const int threads = 256;
    const int blocks = (int)((total + threads - 1) / threads);

    slice_cuda_copy_generic_kernel<<<blocks, threads>>>(
        static_cast<const Word*>(bottom_blob.gpu_data),
        static_cast<Word*>(top_blob.gpu_data),
        dims,
        axis,
        bottom_blob.w,
        bottom_blob.h,
        bottom_blob.cstep,
        top_blob.w,
        top_blob.h,
        top_blob.d,
        top_blob.c,
        top_blob.cstep,
        offset,
        total);

    return cudaGetLastError();
}

int slice_cuda_copy_generic(const CudaMat& bottom_blob, CudaMat& top_blob, int dims, int axis, int offset)
{
    return bottom_blob.elemsize == 2u ? copy_slice<unsigned short>(bottom_blob, top_blob, dims, axis, offset)
                                      : copy_slice<float>(bottom_blob, top_blob, dims, axis, offset);
}

} // namespace ncnn

#endif // NCNN_CUDA
