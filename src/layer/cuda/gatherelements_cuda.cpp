// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gatherelements_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    static int gatherelements_error(const char* reason, int code = -1, const char* detail = "")
    {
#if NCNN_STDIO && defined(NDEBUG)
        // NCNN_LOGE is disabled in Release. Keep failures visible during benchmarks.
        fprintf(stderr, "  *  CUDA GatherElements forward failed  %s%s\n", reason, detail);
#else
        NCNN_LOGE("  *  CUDA GatherElements forward failed  %s%s", reason, detail);
#endif
        return code;
    }

    static bool valid_layout(const CudaMat& m)
    {
        if (!m.gpu_data || !m.elemsize || m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0)
            return false;
        if ((m.dims < 4 && m.d != 1) || (m.dims < 3 && m.c != 1) || (m.dims < 2 && m.h != 1))
            return false;

        // CudaMat bounds offsets to int. A view can end before the last channel's padding.
        if (m.w > INT_MAX / m.h / m.d || m.cstep > (size_t)INT_MAX / m.c)
            return false;
        const size_t plane = (size_t)m.w * m.h * m.d;
        return (m.c == 1 || m.cstep >= plane) && (m.c - 1) * m.cstep + plane <= m.alloc_bytes / m.elemsize;
    }

    GatherElements_cuda::GatherElements_cuda()
        : axis(0)
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int GatherElements_cuda::load_param(const ParamDict& pd)
    {
        axis = pd.get(0, 0);
        return 0;
    }

    int GatherElements_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA GatherElements forward  axis=%d", axis);
        if (input_blobs.size() != 2 || output_blobs.size() != 1)
            return gatherelements_error("expected data, indices and one output slot");

        const CudaMat& data = input_blobs[0];
        const CudaMat& indices = input_blobs[1];
        const int dims = data.dims;
        if (dims < 1 || dims > 4 || indices.dims != dims)
            return gatherelements_error("data and indices must have the same rank from 1 to 4");
        if (axis < -dims || axis >= dims)
            return gatherelements_error("axis outside input rank");
        if (!valid_layout(data) || !valid_layout(indices))
            return gatherelements_error("empty input or invalid shape, channel stride or allocation size");

        // CudaMat has no dtype tag. The second input must contain signed int32 indices.
        if (indices.elemsize != 4u)
            return gatherelements_error("indices must use int32 storage");
        const size_t elemsize = data.elemsize;
        if (elemsize != 4u && !(elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage))
            && !(elemsize == 1u && opt.use_int8_storage))
            return gatherelements_error("expected FP32 or enabled FP16, BF16 or INT8 pack1 data");

        // Rank three is C,H,W and skips the physical depth slot.
        const int normalized_axis = axis < 0 ? axis + dims : axis;
        const int slot = dims == 3 && normalized_axis == 0 ? 3 : dims - 1 - normalized_axis;
        if ((slot != 0 && indices.w > data.w) || (slot != 1 && indices.h > data.h)
            || (slot != 2 && indices.d > data.d) || (slot != 3 && indices.c > data.c))
            return gatherelements_error("indices exceed data shape outside the gather axis");

        CudaMat& output_blob = output_blobs[0];
        const bool reuse = output_blob.dims == dims && output_blob.elemsize == elemsize
                           && output_blob.w == indices.w && output_blob.h == indices.h
                           && output_blob.d == indices.d && output_blob.c == indices.c
                           && output_blob.allocator == opt.blob_cudaallocator && valid_layout(output_blob)
                           && output_blob.gpu_data != data.gpu_data && output_blob.gpu_data != indices.gpu_data
                           && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1;
        if (!reuse)
        {
            if (dims == 1)
                output_blob.create(indices.w, elemsize, opt.blob_cudaallocator);
            else if (dims == 2)
                output_blob.create(indices.w, indices.h, elemsize, opt.blob_cudaallocator);
            else if (dims == 3)
                output_blob.create(indices.w, indices.h, indices.c, elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(indices.w, indices.h, indices.d, indices.c, elemsize, opt.blob_cudaallocator);
        }
        if (output_blob.empty() || !output_blob.gpu_data)
            return gatherelements_error("output allocation failed", -100);

        const int ret = gatherelements_cuda(data, indices, output_blob, slot);
        if (ret != 0)
            return gatherelements_error("kernel launch failed  ", -1, cudaGetErrorString((cudaError_t)ret));

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA GatherElements forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
