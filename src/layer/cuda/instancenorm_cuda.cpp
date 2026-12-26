// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "instancenorm_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    InstanceNorm_cuda::InstanceNorm_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int InstanceNorm_cuda::load_model(const ModelBin& mb)
    {
        gamma_data_cuda.release();
        beta_data_cuda.release();

        const int ret = InstanceNorm::load_model(mb);
        if (ret != 0 || !affine)
            return ret;

        if (gamma_data.elemsize != sizeof(float) || gamma_data.elempack != 1 || gamma_data.w < channels
            || beta_data.elemsize != sizeof(float) || beta_data.elempack != 1 || beta_data.w < channels)
        {
            NCNN_LOGE("  *  CUDA InstanceNorm load_model failed  invalid FP32 affine weights");
            return -1;
        }
        return 0;
    }

    int InstanceNorm_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (!affine)
            return 0;

        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(gamma_data, gamma_data_cuda, opt_upload);
        if (gamma_data_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA InstanceNorm upload_model failed  gamma_data upload failed");
            return -100;
        }
        cmd.record_upload(beta_data, beta_data_cuda, opt_upload);
        if (beta_data_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA InstanceNorm upload_model failed  beta_data upload failed");
            return -100;
        }
        return 0;
    }

    int InstanceNorm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA InstanceNorm forward  channels=%d eps=%g affine=%d", channels, eps, affine);
        if (!input_blob.gpu_data || input_blob.empty() || (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA InstanceNorm forward failed  empty input or unsupported storage type");
            return -1;
        }

        CudaMat output;
        output.create_like(input_blob, opt.blob_cudaallocator);
        if (!output.gpu_data || output.empty())
        {
            NCNN_LOGE("  *  CUDA InstanceNorm forward failed  output allocation failed");
            return -100;
        }

        const int ret = instancenorm_cuda(input_blob, output, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA InstanceNorm forward failed  instancenorm_cuda returned %d", ret);
            return ret;
        }
        output_blob = output;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA InstanceNorm forward done");
        return 0;
    }

    int InstanceNorm_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA InstanceNorm inplace  channels=%d eps=%g affine=%d", channels, eps, affine);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA InstanceNorm inplace failed  input_blob is empty");
            return -100;
        }

        const int ret = instancenorm_cuda(input_blob, input_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA InstanceNorm inplace failed  instancenorm_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA InstanceNorm inplace done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
