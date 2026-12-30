// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "flip_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Flip_cuda::Flip_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Flip_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Flip forward  axes=%d", axes.w);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Flip forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Flip forward failed  invalid storage or precision options");
            return -1;
        }

        if (axes.empty())
            output_blob = input_blob;
        else
        {
            int mask = 0;
            const int* indices = axes;
            for (int i = 0; i < axes.w; ++i)
            {
                int axis = indices[i] < 0 ? input_blob.dims + indices[i] : indices[i];
                if ((unsigned)axis >= (unsigned)input_blob.dims)
                {
                    NCNN_LOGE("  *  CUDA Flip forward failed  axis %d outside input rank %d", indices[i], input_blob.dims);
                    return -1;
                }
                const int inner = input_blob.dims - 1 - axis;
                mask |= 1 << (input_blob.dims == 3 && inner == 2 ? 3 : inner);
            }
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
            if (output_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Flip forward failed  output allocation failed");
                return -100;
            }
            const int ret = flip_cuda(input_blob, output_blob, mask, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Flip forward failed  flip_cuda returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Flip forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
