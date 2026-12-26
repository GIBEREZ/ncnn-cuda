// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "hardsigmoid_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static bool hardsigmoid_cuda_shapes_match(const CudaMat& input_blob, const CudaMat& output_blob)
    {
        return output_blob.dims == input_blob.dims
               && output_blob.w == input_blob.w
               && output_blob.h == input_blob.h
               && output_blob.d == input_blob.d
               && output_blob.c == input_blob.c
               && output_blob.elemsize == input_blob.elemsize;
    }

    HardSigmoid_cuda::HardSigmoid_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int HardSigmoid_cuda::load_param(const ParamDict& pd)
    {
        return HardSigmoid::load_param(pd);
    }

    int HardSigmoid_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA HardSigmoid forward  alpha=%.4f beta=%.4f lower=%.4f upper=%.4f", alpha, beta, lower, upper);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  expected FP32, FP16 or BF16 input with matching storage options");
            return -100;
        }

        if (output_blob.empty())
            output_blob.create_like(input_blob, opt.blob_cudaallocator);

        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  output allocation failed");
            return -100;
        }
        if (!hardsigmoid_cuda_shapes_match(input_blob, output_blob))
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  output_blob shape does not match input_blob");
            return -100;
        }
        if (output_blob.gpu_data == input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  output_blob aliases input_blob");
            return -100;
        }

        const int ret = hardsigmoid_cuda(input_blob, output_blob, alpha, beta, lower, upper, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  hardsigmoid_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA HardSigmoid forward done");

        return 0;
    }

    int HardSigmoid_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA HardSigmoid inplace  alpha=%.4f beta=%.4f lower=%.4f upper=%.4f", alpha, beta, lower, upper);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid inplace failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA HardSigmoid inplace failed  expected FP32, FP16 or BF16 input with matching storage options");
            return -100;
        }

        const int ret = hardsigmoid_cuda(input_blob, input_blob, alpha, beta, lower, upper, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid inplace failed  hardsigmoid_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA HardSigmoid inplace done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
