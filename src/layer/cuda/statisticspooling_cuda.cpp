// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "statisticspooling_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    StatisticsPooling_cuda::StatisticsPooling_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int StatisticsPooling_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA StatisticsPooling forward  include_stddev=%d", include_stddev);
        if (input_blob.empty())
        {
            NCNN_LOGE("  *  CUDA StatisticsPooling forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA StatisticsPooling forward failed  invalid storage or precision options");
            return -1;
        }

        if (include_stddev && input_blob.c > 0x3fffffff)
        {
            NCNN_LOGE("  *  CUDA StatisticsPooling forward failed  output length exceeds CudaMat limit");
            return -1;
        }
        output_blob.create(input_blob.c * (include_stddev ? 2 : 1), input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA StatisticsPooling forward failed  output allocation failed");
            return -100;
        }
        const int ret = statisticspooling_cuda(input_blob, output_blob, include_stddev != 0, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA StatisticsPooling forward failed  statisticspooling_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA StatisticsPooling forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
