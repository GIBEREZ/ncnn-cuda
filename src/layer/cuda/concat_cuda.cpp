// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "concat_cuda.h"

#if NCNN_CUDA
#include <limits.h>

namespace ncnn {

    Concat_cuda::Concat_cuda()
    {
        one_blob_only = false;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Concat_cuda::load_param(const ParamDict& pd)
    {
        axis = pd.get(0, 0);
        return 0;
    }

    int Concat_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Concat forward  axis=%d inputs=%zu", axis, input_blobs.size());
        if (input_blobs.empty() || output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Concat forward failed  missing input or output blob");
            return -1;
        }

        const CudaMat& first = input_blobs[0];
        const int dims = first.dims;
        const int positive_axis = axis < 0 ? dims + axis : axis;
        if (dims < 1 || dims > 4 || positive_axis < 0 || positive_axis >= dims)
        {
            NCNN_LOGE("  *  CUDA Concat forward failed  invalid rank or axis");
            return -1;
        }

        if (first.elemsize != sizeof(float) && first.elemsize != 1u
            && !(first.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA Concat forward failed  unsupported input storage");
            return -1;
        }

        // Physical order is w,h,d,c. Rank three skips d.
        const int slot = dims == 3 && positive_axis == 0 ? 3 : dims - 1 - positive_axis;
        int shape[] = {first.w, first.h, first.d, first.c};
        shape[slot] = 0;
        for (const CudaMat& in : input_blobs)
        {
            if (in.empty() || in.dims != dims || in.elemsize != first.elemsize)
            {
                NCNN_LOGE("  *  CUDA Concat forward failed  inputs must be nonempty and have equal rank and element size");
                return -1;
            }

            const int sizes[] = {in.w, in.h, in.d, in.c};
            for (int i = 0; i < 4; i++)
                if (i != slot && sizes[i] != shape[i])
                {
                    NCNN_LOGE("  *  CUDA Concat forward failed  input shapes differ outside concatenation axis");
                    return -1;
                }

            if (sizes[slot] > INT_MAX - shape[slot])
            {
                NCNN_LOGE("  *  CUDA Concat forward failed  output extent too large");
                return -100;
            }
            shape[slot] += sizes[slot];
        }

        CudaMat& out = output_blobs[0];
        if (out.empty() || !out.refcount || *out.refcount != 1 || out.allocator != opt.blob_cudaallocator
            || out.dims != dims || out.elemsize != first.elemsize
            || out.w != shape[0] || out.h != shape[1] || out.d != shape[2] || out.c != shape[3])
        {
            if (dims == 1)
                out.create(shape[0], first.elemsize, opt.blob_cudaallocator);
            else if (dims == 2)
                out.create(shape[0], shape[1], first.elemsize, opt.blob_cudaallocator);
            else if (dims == 3)
                out.create(shape[0], shape[1], shape[3], first.elemsize, opt.blob_cudaallocator);
            else
                out.create(shape[0], shape[1], shape[2], shape[3], first.elemsize, opt.blob_cudaallocator);
            if (out.empty())
            {
                NCNN_LOGE("  *  CUDA Concat forward failed  output allocation failed");
                return -100;
            }
        }

        const int ret = concat_cuda(input_blobs, out, slot, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Concat forward failed  concat_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", out.w, out.h, out.d, out.c, out.dims);
        NCNN_LOGE("  *  CUDA Concat forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
