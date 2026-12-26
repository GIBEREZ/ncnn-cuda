// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "batchnorm_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    BatchNorm_cuda::BatchNorm_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int BatchNorm_cuda::load_model(const ModelBin& mb)
    {
        a_data_gpu.release();
        b_data_gpu.release();

        const int ret = BatchNorm::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BatchNorm load_model failed  BatchNorm::load_model returned %d", ret);
            return ret;
        }

        return 0;
    }

    int BatchNorm_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(a_data, a_data_gpu, opt_upload);
        if (a_data_gpu.empty())
        {
            NCNN_LOGE("  *  CUDA BatchNorm upload_model failed  a_data upload failed");
            return -100;
        }
        cmd.record_upload(b_data, b_data_gpu, opt_upload);
        if (b_data_gpu.empty())
        {
            NCNN_LOGE("  *  CUDA BatchNorm upload_model failed  b_data upload failed");
            return -100;
        }
        return 0;
    }

    int BatchNorm_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA BatchNorm inplace  channels=%d eps=%g", channels, eps);
        if (input_blob.empty() || !input_blob.gpu_data || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA BatchNorm inplace failed  empty input or unsupported storage type");
            return -100;
        }
        if (input_blob.dims < 1 || input_blob.dims > 4)
        {
            NCNN_LOGE("  *  CUDA BatchNorm inplace failed  unsupported input rank %d", input_blob.dims);
            return -100;
        }

        const int required_coefficients = input_blob.dims == 1 ? input_blob.w : input_blob.dims == 2 ? input_blob.h : input_blob.c;
        if (a_data_gpu.empty() || b_data_gpu.empty() || !a_data_gpu.gpu_data || !b_data_gpu.gpu_data
                || a_data_gpu.elemsize != sizeof(float) || b_data_gpu.elemsize != sizeof(float)
                || a_data_gpu.w < required_coefficients || b_data_gpu.w < required_coefficients)
        {
            NCNN_LOGE("  *  CUDA BatchNorm inplace failed  missing FP32 coefficients for %d elements, rows or channels", required_coefficients);
            return -100;
        }

        const int ret = batchnorm_cuda_inplace(input_blob, a_data_gpu, b_data_gpu, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA BatchNorm inplace failed  batchnorm_cuda_inplace returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA BatchNorm inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
