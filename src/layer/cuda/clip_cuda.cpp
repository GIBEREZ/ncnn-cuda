// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "clip_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Clip_cuda::Clip_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Clip_cuda::load_param(const ParamDict& pd)
    {
        min = pd.get(0, -FLT_MAX);
        max = pd.get(1, FLT_MAX);

        return 0;
    }

    int Clip_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Clip forward  min=%.4f max=%.4f", min, max);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Clip forward failed  input_blob is empty");
            return -100;
        }

        if (output_blob.empty() || !output_blob.gpu_data || output_blob.dims != input_blob.dims
            || output_blob.w != input_blob.w || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d || output_blob.c != input_blob.c
            || output_blob.elemsize != input_blob.elemsize)
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Clip forward failed  output allocation failed");
            return -100;
        }

        const int ret = clip_cuda(input_blob, output_blob, min, max, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Clip forward failed  clip_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Clip forward done");
        return 0;
    }

    int Clip_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Clip inplace  min=%.4f max=%.4f", min, max);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Clip inplace failed  input_blob is empty");
            return -100;
        }

        const int ret = clip_cuda_inplace(input_blob, min, max, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Clip inplace failed  clip_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Clip inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
