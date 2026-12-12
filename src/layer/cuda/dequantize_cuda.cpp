// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dequantize_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_DEQUANTIZE_CUDA_DEBUG
#define NCNN_DEQUANTIZE_CUDA_DEBUG 0
#endif

#if NCNN_DEQUANTIZE_CUDA_DEBUG
#define DEQUANTIZE_CUDA_DEBUG_LOG(...) NCNN_LOGE(__VA_ARGS__)
#else
#define DEQUANTIZE_CUDA_DEBUG_LOG(...) ((void)0)
#endif

namespace ncnn {

    Dequantize_cuda::Dequantize_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
    }

    int Dequantize_cuda::load_model(const ModelBin& mb)
    {
        int ret = Dequantize::load_model(mb);
        if (ret != 0)
            return ret;

        if (scale_data_size > 1)
        {
            scale_data_gpu = CudaMat(scale_data);
            if (scale_data_gpu.empty() || scale_data_gpu.gpu_data == nullptr)
            {
                NCNN_LOGE("  *  CUDA Dequantize load_model error: scale model upload failed");
                return -100;
            }
        }
        else
        {
            scale_data_gpu.release();
        }

        if (bias_data_size > 1)
        {
            bias_data_gpu = CudaMat(bias_data);
            if (bias_data_gpu.empty() || bias_data_gpu.gpu_data == nullptr)
            {
                NCNN_LOGE("  *  CUDA Dequantize load_model error: bias model upload failed");
                return -100;
            }
        }
        else
        {
            bias_data_gpu.release();
        }

        return 0;
    }

    int Dequantize_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
        DEQUANTIZE_CUDA_DEBUG_LOG("  *  Running CUDA Dequantize forward  scale_data_size=%d bias_data_size=%d", scale_data_size, bias_data_size);

        if (input_blob.empty() || input_blob.gpu_data == nullptr || input_blob.elemsize != sizeof(int))
        {
            NCNN_LOGE("  *  CUDA Dequantize forward failed  input_blob must be non-empty INT32");
            return -100;
        }

        const float scale_value = scale_data_size == 1 ? scale_data[0] : 1.f;
        const float bias_value = bias_data_size == 1 ? bias_data[0] : 0.f;

        const int ret = dequantize_cuda(input_blob, output_blob, scale_data_gpu, scale_data_size, scale_value, bias_data_gpu, bias_data_size, bias_value);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Dequantize forward failed  CUDA execution failed ret=%d", ret);
            return ret;
        }

        DEQUANTIZE_CUDA_DEBUG_LOG("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        DEQUANTIZE_CUDA_DEBUG_LOG("  *  CUDA Dequantize forward done");
        return 0;
    }

} // namespace ncnn

#undef DEQUANTIZE_CUDA_DEBUG_LOG

#endif // NCNN_CUDA
