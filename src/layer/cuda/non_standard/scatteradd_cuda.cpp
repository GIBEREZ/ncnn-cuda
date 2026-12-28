// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "scatteradd_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    static int scatteradd_error(const char* reason, int code = -1)
    {
        NCNN_LOGE("  *  CUDA ScatterAdd forward failed  %s", reason);
        return code;
    }

    ScatterAdd_cuda::ScatterAdd_cuda()
        : axis(0)
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int ScatterAdd_cuda::load_param(const ParamDict& pd)
    {
        axis = pd.get(0, 0);
        return 0;
    }

    static bool valid_layout(const CudaMat& m)
    {
        if (m.empty() || !m.gpu_data || m.w <= 0 || m.h <= 0 || m.d <= 0 || m.c <= 0)
            return false;
        if ((m.dims < 4 && m.d != 1) || (m.dims < 3 && m.c != 1) || (m.dims < 2 && m.h != 1))
            return false;

        // CudaMat::total() and the kernel offsets are 32-bit element counts.
        if (m.cstep > (size_t)INT_MAX / m.c || m.cstep / m.d / m.h < (size_t)m.w)
            return false;

        // A view can end immediately after the final channel's active elements.
        const size_t used = (m.c - 1) * m.cstep + (size_t)m.w * m.h * m.d;
        return m.elemsize != 0 && m.alloc_bytes / m.elemsize >= used;
    }

    int ScatterAdd_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA ScatterAdd forward  axis=%d", axis);
        if (input_blobs.size() != 3 || output_blobs.size() != 1)
            return scatteradd_error("expected data, indices, src and one output");

        const CudaMat& data = input_blobs[0];
        const CudaMat& indices = input_blobs[1];
        const CudaMat& src = input_blobs[2];
        const int dims = data.dims;
        if (dims < 1 || dims > 4 || indices.dims != dims || src.dims != dims || axis < -dims || axis >= dims)
            return scatteradd_error("expected equal ranks 1 to 4 and a valid axis");

        // CudaMat has no scalar type tag. The caller supplies pack1 int32 indices.
        // Explicit BF16 storage takes priority over the default FP16 option.
        const bool narrow = data.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
        if ((data.elemsize != 4u && !narrow) || src.elemsize != data.elemsize || indices.elemsize != sizeof(int))
            return scatteradd_error("expected matching FP32, FP16 or BF16 data and src with int32 indices");
        if (!valid_layout(data) || !valid_layout(indices) || !valid_layout(src))
            return scatteradd_error("empty input or invalid shape, stride or storage size");

        // Physical slots are w, h, d, c. A rank-three tensor omits depth.
        const int positive_axis = axis < 0 ? axis + dims : axis;
        const int slot = dims == 3 && positive_axis == 0 ? 3 : dims - 1 - positive_axis;
        const int sizes[] = {data.w, data.h, data.d, data.c};
        const int updates[] = {indices.w, indices.h, indices.d, indices.c};
        const int source[] = {src.w, src.h, src.d, src.c};
        for (int i = 0; i < 4; i++)
        {
            if (updates[i] > source[i] || (i != slot && updates[i] > sizes[i]))
                return scatteradd_error("indices exceed src or a non-scatter dimension of data");
        }

        CudaMat& output_blob = output_blobs[0];
        if (output_blob.dims != dims || output_blob.w != data.w || output_blob.h != data.h
            || output_blob.d != data.d || output_blob.c != data.c || output_blob.elemsize != data.elemsize
            || output_blob.allocator != opt.blob_cudaallocator || !output_blob.refcount
            || NCNN_XADD(output_blob.refcount, 0) != 1 || !valid_layout(output_blob)
            || output_blob.gpu_data == data.gpu_data || output_blob.gpu_data == indices.gpu_data || output_blob.gpu_data == src.gpu_data)
            output_blob.create_like(data, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
            return scatteradd_error("output allocation failed", -100);

        // A block can own one whole scatter axis for each of its columns.
        // Reserve global FP32 storage only when the updates cannot be tiled.
        const int plane = data.w * data.h * data.d;
        const int strides[] = {1, data.w, data.w * data.h, plane};
        int tile_width = 0;
        if (indices.w == data.w && indices.h == data.h && indices.d == data.d && indices.c == data.c
            && src.w == data.w && src.h == data.h && src.d == data.d
            && (data.c == 1 || (data.cstep == plane && output_blob.cstep == plane && indices.cstep == plane && src.cstep == plane)))
        {
            if (strides[slot] == 1 && sizes[slot] <= 4096)
                tile_width = 1;
            else if (strides[slot] >= 16 && sizes[slot] <= 128)
                tile_width = 32;
        }

        CudaMat workspace;
        if (narrow && !tile_width)
        {
            // Release the accumulator after conversion on the command's stream.
            CudaAllocator* pool = opt.workspace_cudaallocator ? opt.workspace_cudaallocator : cmd.blob_allocator();
            if (!pool)
                return scatteradd_error("FP32 workspace requires a stream-ordered CUDA memory pool", -100);
            workspace.create(data.w * data.h * data.d * data.c, sizeof(float), pool);
            if (workspace.empty() || !workspace.gpu_data)
                return scatteradd_error("FP32 workspace allocation failed", -100);
        }

        const int ret = scatteradd_cuda(input_blobs, output_blob, slot, tile_width, workspace, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ScatterAdd forward failed  scatteradd_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ScatterAdd forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
