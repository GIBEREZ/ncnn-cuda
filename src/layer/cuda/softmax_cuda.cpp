// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "softmax_cuda.h"

#if NCNN_CUDA

#include <cuda_runtime_api.h>

#ifndef NCNN_SOFTMAX_CUDA_DEBUG
#define NCNN_SOFTMAX_CUDA_DEBUG 0
#endif

namespace ncnn {

    Softmax_cuda::Softmax_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
    }

    int Softmax_cuda::load_param(const ParamDict& pd)
    {
        axis = pd.get(0, 0);

        const int fixbug0 = pd.get(1, 0);
        if (fixbug0 == 0 && axis != 0)
        {
            NCNN_LOGE("  *  CUDA Softmax load_param error: parameter file is too old");
            return -1;
        }

        return 0;
    }

    int Softmax_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& /*opt*/) const
    {
#if NCNN_SOFTMAX_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Softmax forward  axis=%d", axis);
#endif

        if (input_blob.empty() || input_blob.gpu_data == 0 || input_blob.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  input is empty or not FP32");
            return -1;
        }

        output_blob.release();
        output_blob.create_like(input_blob);
        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  output allocation failed");
            return -100;
        }

        const int ret = softmax_cuda(input_blob, output_blob, axis);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  CUDA execution failed");
            return ret;
        }

#if NCNN_SOFTMAX_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Softmax forward done");
#endif

        return 0;
    }

    int Softmax_cuda::forward_inplace(CudaMat& input_blob, const Option& /*opt*/) const
    {
#if NCNN_SOFTMAX_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Softmax inplace  axis=%d", axis);
#endif

        if (input_blob.empty() || input_blob.gpu_data == 0 || input_blob.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  CUDA Softmax inplace failed  input is empty or not FP32");
            return -1;
        }

        const int ret = softmax_cuda_inplace(input_blob, axis);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Softmax inplace failed  CUDA execution failed");
            return ret;
        }

#if NCNN_SOFTMAX_CUDA_DEBUG
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Softmax inplace done");
#endif

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
