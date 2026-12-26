// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "rmsnorm_cuda.h"

#if NCNN_CUDA
#include <limits.h>

namespace ncnn {

    int rmsnorm_cuda_error(const char* path, const char* reason, int code)
    {
        NCNN_LOGE("  *  CUDA RMSNorm %s failed  %s", path, reason);
        return code;
    }

    RMSNorm_cuda::RMSNorm_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int RMSNorm_cuda::load_model(const ModelBin& mb)
    {
        gamma_data_cuda.release();

        const int ret = RMSNorm::load_model(mb);
        if (ret != 0 || !affine)
            return ret;

        if (gamma_data.elemsize != sizeof(float) || gamma_data.elempack != 1 || gamma_data.w < affine_size)
        {
            NCNN_LOGE("  *  CUDA RMSNorm load_model failed  invalid FP32 affine weights");
            return -1;
        }
        return 0;
    }

    int RMSNorm_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (!affine)
            return 0;

        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(gamma_data, gamma_data_cuda, opt_upload);
        if (gamma_data_cuda.empty())
        {
            NCNN_LOGE("  *  CUDA RMSNorm upload_model failed  gamma_data upload failed");
            return -100;
        }
        return 0;
    }

    int RMSNorm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        return run(input_blob, output_blob, false, cmd, opt);
    }

    int RMSNorm_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        return run(input_blob, input_blob, true, cmd, opt);
    }

    int RMSNorm_cuda::forward_adaln(const CudaMat& input_blob, const CudaMat& selector, const CudaMat& table, const CudaMat& bias,
                                    int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        return run_adaln(input_blob, 0, selector, table, bias, branch, output_blob, cmd, opt);
    }

    int RMSNorm_cuda::forward_adaln_residual(const CudaMat& input_blob, const CudaMat& residual, const CudaMat& selector,
                                             const CudaMat& table, const CudaMat& bias, int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        return run_adaln(input_blob, &residual, selector, table, bias, branch, output_blob, cmd, opt);
    }

    static bool adaln_matrix(const CudaMat& x, int w, int h)
    {
        return x.dims == 2 && x.gpu_data && x.elemsize == 2u && x.w == w && x.h == h
               && x.c == 1 && x.d == 1 && (size_t)w * h <= x.alloc_bytes / 2;
    }

    int RMSNorm_cuda::run_adaln(const CudaMat& input_blob, const CudaMat* residual, const CudaMat& selector, const CudaMat& table,
                                const CudaMat& bias, int branch, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA RMSNorm forward  adaln_branch=%d residual=%d affine_size=%d eps=%g", branch, residual != 0, affine_size, eps);
        const int w = input_blob.w;
        const int h = input_blob.h;
        if ((!opt.use_fp16_storage && !opt.use_bf16_storage) || w <= 0 || w > INT_MAX / 6 || h <= 0 || w > INT_MAX / h
            || !adaln_matrix(input_blob, w, h) || (residual && !adaln_matrix(*residual, w, h)))
            return rmsnorm_cuda_error("forward", "invalid AdaLN activation layout or storage");
        if (!residual && affine && (affine_size != w || gamma_data_cuda.empty()))
            return rmsnorm_cuda_error("forward", "invalid AdaLN affine weights");
        if ((branch != 0 && branch != 1) || selector.w < 1 || selector.w > 32 || !adaln_matrix(selector, selector.w, h)
            || !adaln_matrix(table, 6 * w, selector.w) || !adaln_matrix(bias, 6 * w, 1))
            return rmsnorm_cuda_error("forward", "invalid AdaLN selector, modulation table, bias or branch");

        CudaMat result;
        result.create_like(input_blob, opt.blob_cudaallocator);
        if (result.empty())
            return rmsnorm_cuda_error("forward", "AdaLN output allocation failed", -100);
        const int ret = rmsnorm_adaln_cuda(input_blob, residual, selector, table, bias, branch, result, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA RMSNorm forward failed  rmsnorm_adaln_cuda returned %d", ret);
            return ret;
        }
        output_blob = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA RMSNorm forward done");
        return 0;
    }

    int RMSNorm_cuda::run(const CudaMat& input_blob, CudaMat& output_blob, bool inplace, CudaCompute& cmd, const Option& opt) const
    {
        const char* path = inplace ? "inplace" : "forward";
        NCNN_LOGE("  *  Running CUDA RMSNorm %s  affine_size=%d eps=%g affine=%d elemsize=%zu bf16=%d fp16=%d fp16a=%d", path, affine_size, eps, affine, input_blob.elemsize, opt.use_bf16_storage, opt.use_fp16_storage, opt.use_fp16_arithmetic);
        if (input_blob.empty() || !input_blob.gpu_data)
            return rmsnorm_cuda_error(path, "empty input");

        CudaMat copy;
        if (!inplace)
        {
            copy.create_like(input_blob, opt.blob_cudaallocator);
            if (copy.empty())
                return rmsnorm_cuda_error(path, "output allocation failed", -100);
        }

        const int ret = rmsnorm_cuda(input_blob, inplace ? output_blob : copy, path, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA RMSNorm %s failed  rmsnorm_cuda returned %d", path, ret);
            return ret;
        }
        if (!inplace)
            output_blob = copy;
        NCNN_LOGE("  *  %s output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", path, output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA RMSNorm %s done", path);
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
