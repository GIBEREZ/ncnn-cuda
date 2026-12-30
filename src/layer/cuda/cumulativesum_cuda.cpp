// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "cumulativesum_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    CumulativeSum_cuda::CumulativeSum_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int CumulativeSum_cuda::load_param(const ParamDict& pd)
    {
        axis = pd.get(0, 0);

        return 0;
    }

    int CumulativeSum_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA CumulativeSum inplace  axis=%d", axis);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  input_blob is empty");
            return -100;
        }

        if (input_blob.dims != 1 && (axis < -input_blob.dims || axis >= input_blob.dims))
        {
            NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  invalid axis=%d for dims=%d", axis, input_blob.dims);
            return -1;
        }

        const int ret = cumulativesum_cuda_inplace(input_blob, axis, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA CumulativeSum inplace failed  cumulativesum_cuda_inplace returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA CumulativeSum inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
