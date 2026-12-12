// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reshape_cuda.h"

#if NCNN_CUDA
#include <cuda_runtime.h>

namespace ncnn {

__global__ void reshape_cstep_copy_kernel(const unsigned char* src,
                                          unsigned char* dst,
                                          size_t total,
                                          size_t in_channel_size,
                                          size_t in_cstep,
                                          size_t out_channel_size,
                                          size_t out_cstep,
                                          size_t element_bytes)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total)
        return;

    const size_t in_channel = i / in_channel_size;
    const size_t in_offset = in_channel * in_cstep + i % in_channel_size;
    const size_t out_channel = i / out_channel_size;
    const size_t out_offset = out_channel * out_cstep + i % out_channel_size;

    const unsigned char* srcptr = src + in_offset * element_bytes;
    unsigned char* dstptr = dst + out_offset * element_bytes;
    for (size_t j = 0; j < element_bytes; j++)
        dstptr[j] = srcptr[j];
}

int Reshape_cuda::reshape_cuda(const CudaMat& input_blob, CudaMat& output_blob, int rank, int outw, int outh, int outd, int outc, const Option& opt) const
{
    const size_t total = (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.c;

    size_t in_channel_size = total;
    size_t in_cstep = total;
    if (input_blob.dims >= 3)
    {
        in_channel_size = (size_t)input_blob.w * input_blob.h * input_blob.d;
        in_cstep = input_blob.cstep;
    }

    size_t out_channel_size = total;
    if (rank >= 3)
        out_channel_size = rank == 3 ? (size_t)outw * outh : (size_t)outw * outh * outd;

    const size_t out_cstep = alignSize(out_channel_size * input_blob.elemsize, 16) / input_blob.elemsize;

    const bool input_contiguous = input_blob.dims < 3 || in_cstep == in_channel_size;
    const bool output_contiguous = rank < 3 || out_cstep == out_channel_size;
    const bool same_partition = in_channel_size == out_channel_size && in_cstep == out_cstep;

    if ((input_contiguous && output_contiguous) || same_partition)
    {
        output_blob = input_blob;
        output_blob.dims = rank;
        output_blob.w = outw;
        output_blob.h = outh;
        output_blob.d = rank == 4 ? outd : 1;
        output_blob.c = rank >= 3 ? outc : 1;
        output_blob.cstep = out_cstep;
        return 0;
    }

    const bool reuse_output = output_blob.dims == rank
                              && output_blob.w == outw
                              && output_blob.h == outh
                              && output_blob.d == (rank == 4 ? outd : 1)
                              && output_blob.c == (rank >= 3 ? outc : 1)
                              && output_blob.allocator == opt.blob_cudaallocator
                              && output_blob.elemsize == input_blob.elemsize
                              && output_blob.gpu_data != input_blob.gpu_data;

    CudaMat copy_blob;
    if (reuse_output)
    {
        copy_blob = output_blob;
    }
    else
    {
        if (rank == 1)
            copy_blob.create(outw, input_blob.elemsize, opt.blob_cudaallocator);
        if (rank == 2)
            copy_blob.create(outw, outh, input_blob.elemsize, opt.blob_cudaallocator);
        if (rank == 3)
            copy_blob.create(outw, outh, outc, input_blob.elemsize, opt.blob_cudaallocator);
        if (rank == 4)
            copy_blob.create(outw, outh, outd, outc, input_blob.elemsize, opt.blob_cudaallocator);
    }

    if (copy_blob.empty())
        return -100;

    const int block_size = 256;
    const int grid_size = (int)((total + block_size - 1) / block_size);
    reshape_cstep_copy_kernel<<<grid_size, block_size>>>(
        static_cast<const unsigned char*>(input_blob.gpu_data),
        static_cast<unsigned char*>(copy_blob.gpu_data),
        total,
        in_channel_size,
        in_cstep,
        out_channel_size,
        out_cstep,
        input_blob.elemsize);

    const cudaError_t launch_error = cudaGetLastError();
    if (launch_error != cudaSuccess)
    {
        NCNN_LOGE("  *  CUDA Reshape forward failed  channel copy launch failed  %s", cudaGetErrorString(launch_error));
        return -1;
    }

    output_blob = copy_blob;
    return 0;
}

} // namespace ncnn
#endif // NCNN_CUDA
