// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deepcopy_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    DeepCopy_cuda::DeepCopy_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int DeepCopy_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
        NCNN_LOGE("  *  Running CUDA DeepCopy forward");

        if (input_blob.empty() || input_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  input blob is empty");
            return -100;
        }

        const int ret = deepcopy_cuda(input_blob, output_blob);
        if (ret == -100)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  output allocation failed");
            return ret;
        }
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  ret=%d", ret);
            return ret;
        }

        if (output_blob.empty() || output_blob.gpu_data == nullptr)
        {
            NCNN_LOGE("  *  CUDA DeepCopy forward failed  output blob is empty");
            return -100;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA DeepCopy forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
