// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "log_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Log_cuda::Log_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Log_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Log::load_param(pd);
        if (ret != 0)
            return ret;

        log_base_inv = base == -1.f ? 1.f : 1.f / logf(base);
        return 0;
    }

    static bool log_valid_layout(const CudaMat& blob)
    {
        if (blob.empty() || !blob.gpu_data || !blob.elemsize || blob.dims < 1 || blob.dims > 4)
            return false;

        if (blob.refcount)
            return true;

        // External views may end at the last valid element, before the padding.
        const size_t plane = (size_t)blob.w * blob.h * blob.d;
        const size_t available = blob.alloc_bytes / blob.elemsize;
        return blob.cstep >= plane && available >= plane && (available - plane) / blob.cstep >= (size_t)blob.c - 1;
    }

    int Log_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Log forward  base=%.4f scale=%.4f shift=%.4f", base, scale, shift);
        if (!log_valid_layout(input_blob))
        {
            NCNN_LOGE("  *  CUDA Log forward failed  empty input or invalid input layout");
            return -100;
        }

        if (output_blob.dims != input_blob.dims || output_blob.w != input_blob.w || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d || output_blob.c != input_blob.c || output_blob.elemsize != input_blob.elemsize
            || !log_valid_layout(output_blob))
            output_blob.create_like(input_blob, opt.blob_cudaallocator);

        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Log forward failed  output allocation failed");
            return -100;
        }

        const int ret = log_cuda(input_blob, output_blob, scale, shift, log_base_inv, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Log forward failed  log_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Log forward done");
        return 0;
    }

    int Log_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Log inplace  base=%.4f scale=%.4f shift=%.4f", base, scale, shift);
        if (!log_valid_layout(input_blob))
        {
            NCNN_LOGE("  *  CUDA Log inplace failed  empty input or invalid input layout");
            return -100;
        }

        const int ret = log_cuda_inplace(input_blob, scale, shift, log_base_inv, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Log inplace failed  log_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Log inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
