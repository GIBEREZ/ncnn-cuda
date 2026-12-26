// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gelu_cuda.h"

#if NCNN_CUDA
namespace ncnn {

    GELU_cuda::GELU_cuda()
        : fast_gelu(false)
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int GELU_cuda::load_param(const ParamDict& pd)
    {
        fast_gelu = pd.get(0, 0) != 0;
        return 0;
    }

    int GELU_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA GELU forward  fast_gelu=%d", (int)fast_gelu);
        CudaMat result = output_blob;
        if (result.empty() || result.gpu_data == input_blob.gpu_data || result.dims != input_blob.dims
            || result.w != input_blob.w || result.h != input_blob.h || result.d != input_blob.d || result.c != input_blob.c
            || result.elemsize != input_blob.elemsize || result.allocator != opt.blob_cudaallocator)
            result.create_like(input_blob, opt.blob_cudaallocator);
        if (result.empty())
        {
            NCNN_LOGE("  *  CUDA GELU forward failed  output allocation failed");
            return -100;
        }
        const int ret = gelu_cuda(input_blob, result, fast_gelu, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GELU forward failed  gelu_cuda returned %d", ret);
            return ret;
        }
        output_blob = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA GELU forward done");
        return 0;
    }

    int GELU_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA GELU inplace  fast_gelu=%d", (int)fast_gelu);
        const int ret = gelu_cuda(input_blob, input_blob, fast_gelu, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GELU inplace failed  gelu_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA GELU inplace done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
