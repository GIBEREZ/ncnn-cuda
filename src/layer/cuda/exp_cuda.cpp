// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "exp_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Exp_cuda::Exp_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Exp_cuda::load_param(const ParamDict& pd)
    {
        base = pd.get(0, -1.f);
        scale = pd.get(1, 1.f);
        shift = pd.get(2, 0.f);
        return 0;
    }

    int Exp_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Exp forward  base=%.4f scale=%.4f shift=%.4f", base, scale, shift);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Exp forward failed  input_blob is empty");
            return -100;
        }

        if (output_blob.empty() || !output_blob.gpu_data || output_blob.dims != input_blob.dims
            || output_blob.w != input_blob.w || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d || output_blob.c != input_blob.c
            || output_blob.elemsize != input_blob.elemsize)
            output_blob.create_like(input_blob, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Exp forward failed  output allocation failed");
            return -100;
        }

        const int ret = exp_cuda(input_blob, output_blob, base, scale, shift, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Exp forward failed  exp_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Exp forward done");
        return 0;
    }

    int Exp_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Exp inplace  base=%.4f scale=%.4f shift=%.4f", base, scale, shift);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Exp inplace failed  input_blob is empty");
            return -100;
        }

        const int ret = exp_cuda_inplace(input_blob, base, scale, shift, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Exp inplace failed  exp_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Exp inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
