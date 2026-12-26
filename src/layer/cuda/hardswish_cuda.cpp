// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause
// HardSwish CUDA layer implementation

#include "hardswish_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    HardSwish_cuda::HardSwish_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int HardSwish_cuda::load_param(const ParamDict& pd)
    {
        alpha = pd.get(0, 0.2f);
        beta = pd.get(1, 0.5f);
        return 0;
    }

    int HardSwish_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA HardSwish forward  alpha=%.4f beta=%.4f", alpha, beta);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA HardSwish forward failed  input_blob is empty");
            return -100;
        }

        if (output_blob.empty() || !output_blob.gpu_data || output_blob.dims != input_blob.dims
            || output_blob.w != input_blob.w || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d || output_blob.c != input_blob.c
            || output_blob.elemsize != input_blob.elemsize)
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA HardSwish forward failed  output allocation failed");
            return -100;
        }

        const int ret = hardswish_cuda(input_blob, output_blob, alpha, beta, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSwish forward failed  hardswish_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA HardSwish forward done");
        return 0;
    }

    int HardSwish_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA HardSwish inplace  alpha=%.4f beta=%.4f", alpha, beta);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA HardSwish inplace failed  input_blob is empty");
            return -100;
        }

        const int ret = hardswish_cuda_inplace(input_blob, alpha, beta, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSwish inplace failed  hardswish_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA HardSwish inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
