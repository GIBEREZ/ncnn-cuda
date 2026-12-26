// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "normalize_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Normalize_cuda::Normalize_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Normalize_cuda::load_model(const ModelBin& mb)
    {
        const int ret = Normalize::load_model(mb);
        if (ret != 0)
            return ret;

        if (scale_data.elemsize != sizeof(float) || scale_data.elempack != 1 || scale_data_size <= 0 || scale_data.w < scale_data_size)
            return -1;

        scale_data_cuda.release();
        return 0;
    }

    int Normalize_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(scale_data, scale_data_cuda, opt_upload);
        if (scale_data_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA Normalize upload_model failed  scale_data upload failed");
            return -100;
        }
        return 0;
    }

    int Normalize_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Normalize inplace  across_spatial=%d across_channel=%d channel_shared=%d eps=%g eps_mode=%d", across_spatial, across_channel, channel_shared, eps, eps_mode);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Normalize inplace failed  input_blob is empty");
            return -100;
        }

        const int ret = normalize_cuda_inplace(input_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Normalize inplace failed  normalize_cuda_inplace returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA Normalize inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
