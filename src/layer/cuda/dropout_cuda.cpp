// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dropout_cuda.h"

#if NCNN_CUDA

namespace ncnn {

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
        support_fp16_storage = true;
        support_bf16_storage = true;

        scale = 1.f;
        support_int8_storage = true;
    }

    int Dropout_cuda::load_param(const ParamDict& pd)
    {
        scale = pd.get(0, 1.f);
        support_int8_storage = scale == 1.f;
        return 0;
    }

    int Dropout_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Dropout forward  scale=%.4f", scale);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != sizeof(float)
            && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))
            && !(input_blob.elemsize == 1u && scale == 1.f && opt.use_int8_storage))
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed  expected matching floating storage or unit-scale INT8");
            return -100;
        }

        if (output_blob.empty())
            output_blob.create_like(input_blob, opt.blob_cudaallocator);

        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed  output allocation failed");
            return -100;
        }
        if (!dropout_cuda_shapes_match(input_blob, output_blob))
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed  output_blob shape does not match input_blob");
            return -100;
        }

        const int ret = dropout_cuda(input_blob, output_blob, scale, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Dropout forward failed  dropout_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Dropout forward done");

        return 0;
    }

    int Dropout_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Dropout inplace  scale=%.4f", scale);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Dropout inplace failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != sizeof(float)
            && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))
            && !(input_blob.elemsize == 1u && scale == 1.f && opt.use_int8_storage))
        {
            NCNN_LOGE("  *  CUDA Dropout inplace failed  expected matching floating storage or unit-scale INT8");
            return -100;
        }

        if (scale != 1.f)
        {
            const int ret = dropout_cuda_inplace(input_blob, scale, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Dropout inplace failed  dropout_cuda_inplace returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Dropout inplace done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
