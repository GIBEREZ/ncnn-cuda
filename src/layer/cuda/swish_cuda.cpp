// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "swish_cuda.h"

#if NCNN_CUDA
namespace ncnn {

    Swish_cuda::Swish_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Swish_cuda::forward(const CudaMat& input, CudaMat& output, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Swish forward");
        CudaMat result = output;
        if (result.empty() || result.gpu_data == input.gpu_data || result.dims != input.dims
            || result.w != input.w || result.h != input.h || result.d != input.d || result.c != input.c
            || result.elemsize != input.elemsize || result.allocator != opt.blob_cudaallocator)
            result.create_like(input, opt.blob_cudaallocator);
        if (result.empty())
        {
            NCNN_LOGE("  *  CUDA Swish forward output allocation failed");
            return -100;
        }
        int ret = swish_cuda(input, result, opt);
        if (ret)
        {
            NCNN_LOGE("  *  CUDA Swish forward invalid input or kernel submission failed (%d)", ret);
            return ret;
        }
        output = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output.w, output.h, output.d, output.c, output.dims);
        NCNN_LOGE("  *  CUDA Swish forward done");
        return 0;
    }

    int Swish_cuda::forward_inplace(CudaMat& blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Swish inplace");
        int ret = swish_cuda(blob, blob, opt);
        if (ret)
        {
            NCNN_LOGE("  *  CUDA Swish inplace invalid input or kernel submission failed (%d)", ret);
            return ret;
        }
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", blob.w, blob.h, blob.d, blob.c, blob.dims);
        NCNN_LOGE("  *  CUDA Swish inplace done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
