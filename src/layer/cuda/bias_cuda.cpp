// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "bias_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Bias_cuda::Bias_cuda()
    {
        one_blob_only = true;
        support_inplace = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Bias_cuda::load_param(const ParamDict& pd)
    {
        bias_data_size = pd.get(0, 0);
        return 0;
    }

    int Bias_cuda::load_model(const ModelBin& mb)
    {
        bias_blob.release();
        bias_data = mb.load(bias_data_size, 1);
        if (bias_data.empty() || bias_data.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  CUDA Bias load_model failed  missing FP32 bias data");
            return -100;
        }
        return 0;
    }

    int Bias_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(bias_data, bias_blob, opt_upload);
        if (bias_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Bias upload_model failed  bias_data upload failed");
            return -100;
        }
        return 0;
    }

    int Bias_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Bias inplace  bias_data_size=%d", bias_data_size);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  input_blob is empty");
            return -100;
        }
        if (bias_blob.empty() || bias_blob.elemsize != sizeof(float) || bias_blob.w < input_blob.c)
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  expected one FP32 bias per channel");
            return -100;
        }

        const int ret = bias_cuda_inplace(input_blob, bias_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Bias inplace failed  bias_cuda_inplace returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Bias inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
