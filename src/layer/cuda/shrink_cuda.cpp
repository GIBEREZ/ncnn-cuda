// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "shrink_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Shrink_cuda::Shrink_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Shrink_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Shrink inplace  bias=%.4f lambd=%.4f", bias, lambd);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Shrink inplace failed  input_blob is empty");
            return -100;
        }

        const int ret = shrink_cuda_inplace(input_blob, bias, lambd, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Shrink inplace failed  shrink_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Shrink inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
