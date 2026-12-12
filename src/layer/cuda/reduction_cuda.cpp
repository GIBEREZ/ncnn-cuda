// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reduction_cuda.h"

#if NCNN_CUDA
namespace ncnn {

    Reduction_cuda::Reduction_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Reduction_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Reduction forward  operation=%d reduce_all=%d keepdims=%d coeff=%g", operation, reduce_all, keepdims, coeff);
        int ret = reduction_cuda(input_blob, output_blob, opt);
        if (ret)
        {
            NCNN_LOGE("  *  CUDA Reduction forward failed  execution failed (%d)", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Reduction forward done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
