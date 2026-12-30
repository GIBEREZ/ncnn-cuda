// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "input_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Input_cuda::Input_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Input_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Input inplace  w=%d h=%d d=%d c=%d", w, h, d, c);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Input inplace failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u && input_blob.elemsize != 1u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Input inplace failed  invalid storage or precision options");
            return -1;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Input inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
