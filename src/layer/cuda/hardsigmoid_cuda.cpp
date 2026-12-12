// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "hardsigmoid_cuda.h"

#if NCNN_CUDA

#include <cstdlib>

namespace ncnn {

    static bool hardsigmoid_cuda_debug_enabled()
    {
        static const bool enabled = getenv("NCNN_CUDA_DEBUG") != 0;
        return enabled;
    }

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
    }

    int HardSigmoid_cuda::load_param(const ParamDict& pd)
    {
        return HardSigmoid::load_param(pd);
    }

    int HardSigmoid_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
        const bool debug = hardsigmoid_cuda_debug_enabled();
        if (debug)
            NCNN_LOGE("  *  Running CUDA HardSigmoid forward  alpha=%.4f beta=%.4f lower=%.4f upper=%.4f", alpha, beta, lower, upper);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  only FP32 input is supported");
            return -100;
        }

        if (output_blob.empty())
            output_blob.create_like(input_blob);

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

        int ret = hardsigmoid_cuda(input_blob, output_blob, alpha, beta, lower, upper);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid forward failed  kernel launch failed");
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
            NCNN_LOGE("  *  CUDA HardSigmoid forward done");
        }

        return 0;
    }

    int HardSigmoid_cuda::forward_inplace(CudaMat& input_blob, const Option& /*opt*/) const
    {
        const bool debug = hardsigmoid_cuda_debug_enabled();
        if (debug)
            NCNN_LOGE("  *  Running CUDA HardSigmoid inplace  alpha=%.4f beta=%.4f lower=%.4f upper=%.4f", alpha, beta, lower, upper);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid inplace failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid inplace failed  only FP32 input is supported");
            return -100;
        }

        int ret = hardsigmoid_cuda(input_blob, input_blob, alpha, beta, lower, upper);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA HardSigmoid inplace failed  kernel launch failed");
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
            NCNN_LOGE("  *  CUDA HardSigmoid inplace done");
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
