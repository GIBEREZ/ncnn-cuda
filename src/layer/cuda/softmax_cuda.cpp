// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "softmax_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Softmax_cuda::Softmax_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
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

    int Softmax_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Softmax forward  axis=%d", axis);

        if (input_blob.empty() || input_blob.gpu_data == 0 || (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  empty input or unsupported storage");
            return -1;
        }

        output_blob.release();
        output_blob.create_like(input_blob, opt.blob_cudaallocator);
        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  output allocation failed");
            return -100;
        }

        const int ret = softmax_cuda(input_blob, output_blob, axis, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Softmax forward failed  softmax_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Softmax forward done");

        return 0;
    }

    int Softmax_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Softmax inplace  axis=%d", axis);

        if (input_blob.empty() || input_blob.gpu_data == 0 || (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA Softmax inplace failed  empty input or unsupported storage");
            return -1;
        }

        const int ret = softmax_cuda_inplace(input_blob, axis, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Softmax inplace failed  softmax_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Softmax inplace done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
