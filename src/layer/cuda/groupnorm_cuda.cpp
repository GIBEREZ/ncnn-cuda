// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "groupnorm_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    int groupnorm_cuda_error(const char* path, const char* reason, int code)
    {
        NCNN_LOGE("  *  CUDA GroupNorm %s failed  %s", path, reason);
        return code;
    }

    GroupNorm_cuda::GroupNorm_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int GroupNorm_cuda::load_model(const ModelBin& mb)
    {
        gamma_data_cuda.release();
        beta_data_cuda.release();

        const int ret = GroupNorm::load_model(mb);
        if (ret != 0 || !affine)
            return ret;

        if (gamma_data.elemsize != sizeof(float) || gamma_data.elempack != 1 || gamma_data.w < channels
            || beta_data.elemsize != sizeof(float) || beta_data.elempack != 1 || beta_data.w < channels)
        {
            NCNN_LOGE("  *  CUDA GroupNorm load_model failed  invalid FP32 affine weights");
            return -1;
        }
        return 0;
    }

    int GroupNorm_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (!affine)
            return 0;

        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(gamma_data, gamma_data_cuda, opt_upload);
        if (gamma_data_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA GroupNorm upload_model failed  gamma_data upload failed");
            return -100;
        }
        cmd.record_upload(beta_data, beta_data_cuda, opt_upload);
        if (beta_data_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA GroupNorm upload_model failed  beta_data upload failed");
            return -100;
        }
        return 0;
    }

    int GroupNorm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        return run(input_blob, output_blob, false, cmd, opt);
    }

    int GroupNorm_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        return run(input_blob, input_blob, true, cmd, opt);
    }

    int GroupNorm_cuda::run(const CudaMat& input_blob, CudaMat& output_blob, bool inplace, CudaCompute& cmd, const Option& opt) const
    {
        const char* path = inplace ? "inplace" : "forward";
        NCNN_LOGE("  *  Running CUDA GroupNorm %s  group=%d channels=%d eps=%g affine=%d elemsize=%zu bf16=%d fp16=%d fp16a=%d", path, group, channels, eps, affine, input_blob.elemsize, opt.use_bf16_storage, opt.use_fp16_storage, opt.use_fp16_arithmetic);
        if (input_blob.empty() || !input_blob.gpu_data)
            return groupnorm_cuda_error(path, "empty input");

        CudaMat copy;
        if (!inplace)
        {
            copy.create_like(input_blob, opt.blob_cudaallocator);
            if (copy.empty())
                return groupnorm_cuda_error(path, "output allocation failed", -100);
        }

        const int ret = groupnorm_cuda(input_blob, inplace ? output_blob : copy, path, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GroupNorm %s failed  groupnorm_cuda returned %d", path, ret);
            return ret;
        }
        if (!inplace)
            output_blob = copy;
        NCNN_LOGE("  *  %s output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", path, output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA GroupNorm %s done", path);
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
