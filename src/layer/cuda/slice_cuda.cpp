// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "slice_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <stdint.h>

namespace ncnn {

    Slice_cuda::Slice_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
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

        int slice = slices_ptr[output_index];
        if (slice == -233)
            slice = (extent - start) / (output_count - output_index);

        return slice;
    }

    // CudaMat uses 32-bit element offsets. A view may end at the last
    // valid element, without the final channel's alignment padding.
    static bool valid_slice_storage(const CudaMat& blob)
    {
        if (!blob.gpu_data || blob.w <= 0 || blob.h <= 0 || blob.d <= 0 || blob.c <= 0)
            return false;
        if ((blob.dims < 2 && blob.h != 1) || (blob.dims < 3 && blob.c != 1) || (blob.dims < 4 && blob.d != 1))
            return false;
        if (blob.w > INT_MAX / blob.h || blob.w * blob.h > INT_MAX / blob.d)
            return false;

        const size_t plane = (size_t)blob.w * blob.h * blob.d;
        if (blob.c > 1 && (blob.cstep < plane || blob.cstep > (size_t)INT_MAX / blob.c))
            return false;

        const size_t span = (blob.c - 1) * blob.cstep + plane;
        return span <= blob.alloc_bytes / blob.elemsize;
    }

    static bool overlaps_input(const CudaMat& input_blob, const CudaMat& output_blob)
    {
        const uintptr_t src = reinterpret_cast<uintptr_t>(input_blob.gpu_data);
        const uintptr_t dst = reinterpret_cast<uintptr_t>(output_blob.gpu_data);
        return src <= dst ? dst - src < input_blob.alloc_bytes : src - dst < output_blob.alloc_bytes;
    }

    int Slice_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Slice forward  axis=%d outputs=%zu", axis, output_blobs.size());
        if (input_blobs.empty() || output_blobs.empty() || output_blobs.size() > INT_MAX || &input_blobs == &output_blobs)
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  invalid input or output list");
            return -1;
        }

        const CudaMat& input_blob = input_blobs[0];
        const size_t elemsize = input_blob.elemsize;
        if (elemsize != sizeof(float) && elemsize != 1u && !(elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  unsupported input storage");
            return -1;
        }

        const int dims = input_blob.dims;
        const int positive_axis = axis < 0 ? dims + axis : axis;
        if (dims < 1 || dims > 4 || positive_axis < 0 || positive_axis >= dims || !valid_slice_storage(input_blob))
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  invalid input layout or axis");
            return -1;
        }

        const int* slices_ptr = slices;
        const int* indices_ptr = indices;
        const int output_count = (int)output_blobs.size();
        if (indices_ptr ? indices.w < output_count - 1 : !slices_ptr || slices.w < output_count)
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  missing slice sizes or indices");
            return -1;
        }

        // Convert the NCNN axis to a w/h/d/c slot, skipping depth for 3D.
        const int slot = dims == 3 && positive_axis == 0 ? 3 : dims - 1 - positive_axis;
        int shape[4] = {input_blob.w, input_blob.h, input_blob.d, input_blob.c};
        const int extent = shape[slot];
        int start = 0;
        CudaMat input_owner;
        for (int i = 0; i < output_count; i++)
        {
            const int slice = get_slice_size(slices_ptr, indices_ptr, i, output_count, start, extent);
            if (slice <= 0 || slice > extent - start)
            {
                NCNN_LOGE("  *  CUDA Slice forward failed  invalid slice size for output_blob[%d]", i);
                return -1;
            }

            shape[slot] = slice;
            CudaMat& output_blob = output_blobs[i];
            // Reuse only caller-owned, unshared storage. Never retain an output
            // in the layer after its consumer releases it.
            const bool unique = output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
            const bool overlap = unique && overlaps_input(input_blob, output_blob);
            if (overlap)
                input_owner = output_blob; // Keep a non-owning input view alive until submission.

            const bool reuse = unique && !overlap && output_blob.allocator == opt.blob_cudaallocator
                               && output_blob.dims == dims && output_blob.elemsize == elemsize
                               && output_blob.w == shape[0] && output_blob.h == shape[1]
                               && output_blob.d == shape[2] && output_blob.c == shape[3]
                               && valid_slice_storage(output_blob)
                               && output_blob.cstep >= (size_t)shape[0] * shape[1] * shape[2];
            if (!reuse)
            {
                if (dims == 1)
                    output_blob.create(shape[0], elemsize, opt.blob_cudaallocator);
                else if (dims == 2)
                    output_blob.create(shape[0], shape[1], elemsize, opt.blob_cudaallocator);
                else if (dims == 3)
                    output_blob.create(shape[0], shape[1], shape[3], elemsize, opt.blob_cudaallocator);
                else
                    output_blob.create(shape[0], shape[1], shape[2], shape[3], elemsize, opt.blob_cudaallocator);
            }
            if (output_blob.empty() || !output_blob.gpu_data)
            {
                NCNN_LOGE("  *  CUDA Slice forward failed  allocation failed for output_blob[%d]", i);
                return -100;
            }

            start += slice;
        }

        const int ret = slice_cuda(input_blob, output_blobs, slot, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Slice forward failed  slice_cuda returned %d", ret);
            return ret;
        }

        for (int i = 0; i < output_count; i++)
        {
            NCNN_LOGE("  *  forward output_blob[%d] w=%d,h=%d,d=%d,c=%d,dims=%d", i, output_blobs[i].w, output_blobs[i].h, output_blobs[i].d, output_blobs[i].c, output_blobs[i].dims);
        }
        NCNN_LOGE("  *  CUDA Slice forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
