// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "copyto_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    CopyTo_cuda::CopyTo_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int CopyTo_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CopyTo forward  offsets=%d,%d,%d,%d starts=%d axes=%d", woffset, hoffset, doffset, coffset, starts.w, axes.w);
        if (input_blobs.size() != 2 || output_blobs.size() != 1)
        {
            NCNN_LOGE("  *  CUDA CopyTo forward failed  expected two inputs and one output");
            return -1;
        }
        const CudaMat& input_blob = input_blobs[0];
        const CudaMat& source = input_blobs[1];
        CudaMat& output_blob = output_blobs[0];
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA CopyTo forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA CopyTo forward failed  invalid storage or precision options");
            return -1;
        }

        if (source.empty() || source.elemsize != input_blob.elemsize)
        {
            NCNN_LOGE("  *  CUDA CopyTo forward failed  source is empty or storage differs");
            return -1;
        }

        if (source.dims == input_blob.dims && source.w == input_blob.w && source.h == input_blob.h
            && source.d == input_blob.d && source.c == input_blob.c)
        {
            output_blob = source;
        }
        else
        {
            if (!starts.empty() && starts.w != (axes.empty() ? input_blob.dims : axes.w))
            {
                NCNN_LOGE("  *  CUDA CopyTo forward failed  starts and axis counts do not match");
                return -1;
            }
            int x, y, z, q;
            resolve_copyto_offset(input_blob.shape(), x, y, z, q);
            if (input_blob.dims < 4) z = 0;
            if (input_blob.dims < 3) q = 0;
            if (input_blob.dims < 2) y = 0;
            if (x < 0 || y < 0 || z < 0 || q < 0 || x > input_blob.w - source.w || y > input_blob.h - source.h
                || z > input_blob.d - source.d || q > input_blob.c - source.c)
            {
                NCNN_LOGE("  *  CUDA CopyTo forward failed  source region exceeds destination");
                return -1;
            }
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
            if (output_blob.empty())
            {
                NCNN_LOGE("  *  CUDA CopyTo forward failed  output allocation failed");
                return -100;
            }
            const int ret = copyto_cuda(input_blob, source, output_blob, x, y, z, q, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA CopyTo forward failed  copyto_cuda returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA CopyTo forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
