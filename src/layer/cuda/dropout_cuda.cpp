// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dropout_cuda.h"

#if NCNN_CUDA

#include <cstdlib>

namespace ncnn {

    static bool dropout_cuda_debug_enabled()
    {
        static const bool enabled = getenv("NCNN_CUDA_DEBUG") != 0;
        return enabled;
    }

    static bool dropout_cuda_shapes_match(const CudaMat& input_blob, const CudaMat& output_blob)
    {
        return output_blob.dims == input_blob.dims
               && output_blob.w == input_blob.w
               && output_blob.h == input_blob.h
               && output_blob.d == input_blob.d
               && output_blob.c == input_blob.c
               && output_blob.elemsize == input_blob.elemsize;
    }

    Dropout_cuda::Dropout_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;

        scale = 1.f;
    }

    int Dropout_cuda::load_param(const ParamDict& pd)
    {
        scale = pd.get(0, 1.f);
        return 0;
    }

    int Dropout_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
        const bool debug = dropout_cuda_debug_enabled();
        if (debug)
            NCNN_LOGE("  *  Running CUDA Dropout forward  scale=%.4f", scale);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed because input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4)
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed because only FP32 input is supported");
            return -100;
        }

        if (output_blob.empty())
            output_blob.create_like(input_blob);

        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed to allocate output_blob");
            return -100;
        }
        if (!dropout_cuda_shapes_match(input_blob, output_blob))
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed because output_blob shape does not match input_blob");
            return -100;
        }

        int ret = dropout_cuda(input_blob, output_blob, scale);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Dropout forward kernel launch failed");
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
            NCNN_LOGE("  *  CUDA Dropout forward done");
        }

        return 0;
    }

    int Dropout_cuda::forward_inplace(CudaMat& input_blob, const Option& /*opt*/) const
    {
        const bool debug = dropout_cuda_debug_enabled();
        if (debug)
            NCNN_LOGE("  *  Running CUDA Dropout inplace  scale=%.4f", scale);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Dropout inplace failed because input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4)
        {
            NCNN_LOGE("  *  CUDA Dropout inplace failed because only FP32 input is supported");
            return -100;
        }

        if (scale != 1.f)
        {
            int ret = dropout_cuda_inplace(input_blob, scale);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Dropout inplace kernel launch failed");
                return ret;
            }
        }

        if (debug)
        {
            NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
            NCNN_LOGE("  *  CUDA Dropout inplace done");
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
