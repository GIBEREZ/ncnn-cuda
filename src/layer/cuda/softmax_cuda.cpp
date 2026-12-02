// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "softmax_cuda.h"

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
        return 0;
    }

    int Softmax_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Softmax forward  axis=%d", axis);
        softmax_cuda(input_blob, output_blob, axis);
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",output_blob.w,output_blob.h,output_blob.d,output_blob.c,output_blob.dims);
        if (output_blob.empty() || output_blob.gpu_data == nullptr) NCNN_LOGE("  *  output blob gpu_data == nullptr");
        NCNN_LOGE("  *  CUDA Softmax forward done");
        return 0;
    }

    int Softmax_cuda::forward_inplace(CudaMat& input_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Softmax forward_inplace  axis=%d", axis);
        softmax_cuda_inplace(input_blob, axis);
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",input_blob.w,input_blob.h,input_blob.d,input_blob.c,input_blob.dims);
        if (input_blob.empty() || input_blob.gpu_data == nullptr) NCNN_LOGE("  *  output blob gpu_data == nullptr");
        NCNN_LOGE("  *  CUDA Softmax forward_inplace done");
        return 0;
    }

}
