// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "slice_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_SLICE_CUDA_DEBUG
#define NCNN_SLICE_CUDA_DEBUG 0
#endif

namespace ncnn {

    Slice_cuda::Slice_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    static int get_slice_extent(int dims, int positive_axis, int w, int h, int d, int c)
    {
        if (dims == 1)
            return w;
        if (dims == 2)
            return positive_axis == 0 ? h : w;
        if (dims == 3)
            return positive_axis == 0 ? c : positive_axis == 1 ? h : w;
        if (dims == 4)
            return positive_axis == 0 ? c : positive_axis == 1 ? d : positive_axis == 2 ? h : w;

        return 0;
    }

    static int get_slice_size(const int* slices_ptr, const int* indices_ptr, int output_index, int output_count, int start, int extent)
    {
        if (indices_ptr)
        {
            if (output_index == output_count - 1)
                return extent - start;

            const int index = indices_ptr[output_index];
            const int positive_index = index < 0 ? extent + index : index;
            return positive_index - start;
        }

        if (!slices_ptr)
            return -1;

        int slice = slices_ptr[output_index];
        if (slice == -233)
            slice = (extent - start) / (output_count - output_index);

        return slice;
    }

    static void create_slice_output(CudaMat& top_blob, int dims, int positive_axis, int w, int h, int d, int c, int slice, size_t elemsize, CudaAllocator* allocator)
    {
        if (dims == 1)
        {
            top_blob.create(slice, elemsize, allocator);
        }
        else if (dims == 2)
        {
            if (positive_axis == 0)
                top_blob.create(w, slice, elemsize, allocator);
            else
                top_blob.create(slice, h, elemsize, allocator);
        }
        else if (dims == 3)
        {
            if (positive_axis == 0)
                top_blob.create(w, h, slice, elemsize, allocator);
            else if (positive_axis == 1)
                top_blob.create(w, slice, c, elemsize, allocator);
            else
                top_blob.create(slice, h, c, elemsize, allocator);
        }
        else if (dims == 4)
        {
            if (positive_axis == 0)
                top_blob.create(w, h, d, slice, elemsize, allocator);
            else if (positive_axis == 1)
                top_blob.create(w, h, slice, c, elemsize, allocator);
            else if (positive_axis == 2)
                top_blob.create(w, slice, d, c, elemsize, allocator);
            else
                top_blob.create(slice, h, d, c, elemsize, allocator);
        }
    }

    static int copy_contiguous_slice(const unsigned char* src, unsigned char* dst, size_t bytes)
    {
        if (bytes == 0)
            return 0;

        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, 0);
    }

    static bool output_shape_matches(const CudaMat& blob, int dims, int positive_axis, int w, int h, int d, int c, int slice, size_t elemsize)
    {
        if (blob.elemsize != elemsize)
            return false;

        if (dims == 1)
            return blob.dims == 1 && blob.w == slice;
        if (dims == 2)
            return positive_axis == 0 ? blob.dims == 2 && blob.w == w && blob.h == slice : blob.dims == 2 && blob.w == slice && blob.h == h;
        if (dims == 3)
        {
            if (positive_axis == 0)
                return blob.dims == 3 && blob.w == w && blob.h == h && blob.c == slice;
            if (positive_axis == 1)
                return blob.dims == 3 && blob.w == w && blob.h == slice && blob.c == c;

            return blob.dims == 3 && blob.w == slice && blob.h == h && blob.c == c;
        }
        if (dims == 4)
        {
            if (positive_axis == 0)
                return blob.dims == 4 && blob.w == w && blob.h == h && blob.d == d && blob.c == slice;
            if (positive_axis == 1)
                return blob.dims == 4 && blob.w == w && blob.h == h && blob.d == slice && blob.c == c;
            if (positive_axis == 2)
                return blob.dims == 4 && blob.w == w && blob.h == slice && blob.d == d && blob.c == c;

            return blob.dims == 4 && blob.w == slice && blob.h == h && blob.d == d && blob.c == c;
        }

        return false;
    }

    static bool output_cache_available(const CudaMat& blob, int dims, int positive_axis, int w, int h, int d, int c, int slice, size_t elemsize)
    {
        return blob.refcount && NCNN_XADD(blob.refcount, 0) == 1
               && output_shape_matches(blob, dims, positive_axis, w, h, d, c, slice, elemsize);
    }

    int Slice_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
    {
#if NCNN_SLICE_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Slice forward  axis=%d outputs=%zu", axis, top_blobs.size());
#endif
        if (bottom_blobs.empty() || bottom_blobs[0].empty() || top_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  missing input or output");
            return -1;
        }

        std::lock_guard<std::mutex> lock(output_cache_lock);

        const CudaMat& bottom_blob = bottom_blobs[0];
        if (bottom_blob.elemsize != sizeof(float)
                && !(bottom_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  unsupported input storage");
            return -1;
        }

        const int dims = bottom_blob.dims;
        const int positive_axis = axis < 0 ? dims + axis : axis;
        const int w = bottom_blob.w;
        const int h = bottom_blob.h;
        const int d = bottom_blob.d;
        const int c = bottom_blob.c;
        const size_t elemsize = bottom_blob.elemsize;
        const int* slices_ptr = slices;
        const int* indices_ptr = indices;
        const int output_count = (int)top_blobs.size();
        const int extent = get_slice_extent(dims, positive_axis, w, h, d, c);

        if (positive_axis < 0 || positive_axis >= dims || output_count <= 0 || extent <= 0)
            return -1;

        if ((int)output_cache.size() < output_count)
            output_cache.resize(output_count);
        for (int i = 0; i < output_count; i++)
        {
            if (!output_cache[i])
                output_cache[i].reset(new CudaMat);
        }

        int start = 0;
        for (int i = 0; i < output_count; i++)
        {
            const int slice = get_slice_size(slices_ptr, indices_ptr, i, output_count, start, extent);
            if (slice < 0 || start + slice > extent)
                return -1;

            CudaMat& top_blob = top_blobs[i];
            CudaMat& cached_blob = *output_cache[i];
            if (cached_blob.allocator == opt.blob_cudaallocator && output_cache_available(cached_blob, dims, positive_axis, w, h, d, c, slice, elemsize))
            {
                top_blob = cached_blob;
            }
            else
            {
                if (top_blob.allocator == opt.blob_cudaallocator && top_blob.refcount
                        && NCNN_XADD(top_blob.refcount, 0) == (top_blob.gpu_data == cached_blob.gpu_data ? 2 : 1)
                        && top_blob.gpu_data != bottom_blob.gpu_data
                        && output_shape_matches(top_blob, dims, positive_axis, w, h, d, c, slice, elemsize))
                {
                    cached_blob = top_blob;
                }
                else
                {
                    top_blob.release();
                    create_slice_output(top_blob, dims, positive_axis, w, h, d, c, slice, elemsize, opt.blob_cudaallocator);
                    cached_blob = top_blob;
                }
            }
            if (top_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Slice forward failed  allocation failed for output_blob[%d]", i);
                return -100;
            }

            start += slice;
        }

        const bool channel_pair = dims >= 3 && positive_axis == 0 && output_count == 2;
        if (channel_pair)
        {
            const int ret = slice_cuda_channel_pair(bottom_blob, top_blobs[0], top_blobs[1]);
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("  *  CUDA Slice forward failed  channel pair copy: %s", cudaGetErrorString((cudaError_t)ret));
                return -1;
            }
        }

        start = 0;
        for (int i = 0; !channel_pair && i < output_count; i++)
        {
            CudaMat& top_blob = top_blobs[i];
            const int slice = get_slice_extent(dims, positive_axis, top_blob.w, top_blob.h, top_blob.d, top_blob.c);
            const unsigned char* src = static_cast<const unsigned char*>(bottom_blob.gpu_data);
            unsigned char* dst = static_cast<unsigned char*>(top_blob.gpu_data);
            int ret = 0;

            if (dims == 1)
            {
                ret = copy_contiguous_slice(src + (size_t)start * elemsize, dst, (size_t)slice * elemsize);
            }
            else if (dims == 2 && positive_axis == 0)
            {
                ret = copy_contiguous_slice(src + (size_t)start * w * elemsize, dst, (size_t)slice * w * elemsize);
            }
            else if (dims >= 3 && positive_axis == 0)
            {
                ret = cudaMemcpy2DAsync(dst, top_blob.cstep * elemsize, src + (size_t)start * bottom_blob.cstep * elemsize,
                                        bottom_blob.cstep * elemsize, (size_t)w * h * d * elemsize, slice, cudaMemcpyDeviceToDevice);
            }
            else if (dims == 4 && positive_axis == 1)
            {
                const size_t slice_bytes = (size_t)slice * w * h * elemsize;
                for (int q = 0; q < c && ret == 0; q++)
                {
                    const unsigned char* channel_src = src + ((size_t)q * bottom_blob.cstep + (size_t)start * w * h) * elemsize;
                    unsigned char* channel_dst = dst + (size_t)q * top_blob.cstep * elemsize;
                    ret = copy_contiguous_slice(channel_src, channel_dst, slice_bytes);
                }
            }
            else
            {
                ret = slice_cuda_copy_generic(bottom_blob, top_blob, dims, positive_axis, start);
            }

            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Slice forward failed  output_blob[%d] copy failed: %s", i, cudaGetErrorString((cudaError_t)ret));
                return -1;
            }
            start += slice;
        }

#if NCNN_SLICE_CUDA_DEBUG
        for (int i = 0; i < output_count; i++)
        {
            const CudaMat& out = top_blobs[i];
            NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", i, out.w, out.h, out.d, out.c, out.dims);
        }
        NCNN_LOGE("  *  CUDA Slice forward done");
#endif
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
