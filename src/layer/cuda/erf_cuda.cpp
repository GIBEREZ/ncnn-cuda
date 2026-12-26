// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "erf_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static bool erf_cuda_input_valid(const CudaMat& input_blob, const Option& opt)
    {
        return !input_blob.empty() && input_blob.gpu_data
               && input_blob.dims >= 1 && input_blob.dims <= 4
               && (input_blob.elemsize == sizeof(float) || (input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)));
    }

    static bool erf_cuda_output_matches(const CudaMat& output_blob, const CudaMat& input_blob)
    {
        return !output_blob.empty() && output_blob.gpu_data
               && output_blob.dims == input_blob.dims
               && output_blob.w == input_blob.w
               && output_blob.h == input_blob.h
               && output_blob.d == input_blob.d
               && output_blob.c == input_blob.c
               && output_blob.elemsize == input_blob.elemsize;
    }

    Erf_cuda::Erf_cuda()
        : Erf()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Erf_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Erf forward");

        if (!erf_cuda_input_valid(input_blob, opt))
        {
            NCNN_LOGE("  *  CUDA Erf forward failed  invalid input tensor");
            return -1;
        }

        if (!erf_cuda_output_matches(output_blob, input_blob))
            output_blob.create_like(input_blob, opt.blob_cudaallocator);

        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Erf forward failed  cannot allocate output tensor");
            return -100;
        }

        const int ret = erf_cuda(input_blob, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Erf forward failed  erf_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Erf forward done");

        return 0;
    }

    int Erf_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Erf inplace");

        if (!erf_cuda_input_valid(input_blob, opt))
        {
            NCNN_LOGE("  *  CUDA Erf inplace failed  invalid tensor");
            return -1;
        }

        const int ret = erf_cuda_inplace(input_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Erf inplace failed  erf_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Erf inplace done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
