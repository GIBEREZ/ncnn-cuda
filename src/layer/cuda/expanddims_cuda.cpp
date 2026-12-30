// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "expanddims_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    ExpandDims_cuda::ExpandDims_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int ExpandDims_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA ExpandDims forward  axes=%d", axes.w);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA ExpandDims forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA ExpandDims forward failed  invalid storage or precision options");
            return -1;
        }

        // Work in the natural innermost-to-outermost order, without synthetic depth for rank three.
        const int rank = input_blob.dims;
        const int shape[4] = {input_blob.w, input_blob.h, rank == 3 ? input_blob.c : input_blob.d, input_blob.c};
        int out[4] = {1, 1, 1, 1};
        const int out_rank = rank + axes.w <= 4 ? rank + axes.w : rank;
        bool insert[4] = {};
        const int* indices = axes;
        for (int i = 0; i < axes.w && out_rank > rank; ++i)
        {
            const int axis = indices[i] < 0 ? out_rank + indices[i] : indices[i];
            if ((unsigned)axis < (unsigned)out_rank)
                insert[out_rank - 1 - axis] = true;
        }
        for (int i = 0, j = 0; i < out_rank; ++i)
            if (!insert[i] && j < rank)
                out[i] = shape[j++];

        const int outd = out_rank == 4 ? out[2] : 1;
        const int outc = out_rank >= 3 ? out[out_rank - 1] : 1;
        const size_t in_plane = (size_t)input_blob.w * input_blob.h * input_blob.d;
        const size_t out_plane = (size_t)out[0] * out[1] * outd;
        const size_t bytes = input_blob.elemsize;
        const size_t step = alignSize(out_plane * bytes, 16) / bytes;
        const bool contiguous = (input_blob.c == 1 || input_blob.cstep == in_plane) && (outc == 1 || step == out_plane);
        if ((contiguous || (in_plane == out_plane && step == input_blob.cstep)) && step * outc <= input_blob.alloc_bytes / bytes)
        {
            output_blob = input_blob;
            output_blob.dims = out_rank;
            output_blob.w = out[0];
            output_blob.h = out[1];
            output_blob.d = outd;
            output_blob.c = outc;
            output_blob.cstep = step;
        }
        else
        {
            if (out_rank == 1)
                output_blob.create(out[0], bytes, opt.blob_cudaallocator);
            else if (out_rank == 2)
                output_blob.create(out[0], out[1], bytes, opt.blob_cudaallocator);
            else if (out_rank == 3)
                output_blob.create(out[0], out[1], outc, bytes, opt.blob_cudaallocator);
            else
                output_blob.create(out[0], out[1], outd, outc, bytes, opt.blob_cudaallocator);
            if (output_blob.empty())
            {
                NCNN_LOGE("  *  CUDA ExpandDims forward failed  output allocation failed");
                return -100;
            }
            const int ret = expanddims_cuda(input_blob, output_blob, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA ExpandDims forward failed  expanddims_cuda returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ExpandDims forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
