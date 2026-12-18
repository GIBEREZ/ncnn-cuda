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
        const int ret = RMSNorm::load_model(mb);
        if (ret != 0 || !affine)
            return ret;

        if (gamma_data.elemsize != sizeof(float) || gamma_data.w != affine_size)
            return rmsnorm_cuda_error("load_model", "invalid affine weights");

        gamma_data_cuda.release();
        gamma_data_cuda.create(affine_size);
        if (gamma_data_cuda.empty())
            return rmsnorm_cuda_error("load_model", "device weight allocation failed", -100);

        const size_t bytes = affine_size * sizeof(float);
        if (cudaMemcpy(gamma_data_cuda.gpu_data, gamma_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return rmsnorm_cuda_error("load_model", "weight upload failed");

        return 0;
    }

    int RMSNorm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        return run(input_blob, output_blob, opt, false);
    }

    int RMSNorm_cuda::forward_inplace(CudaMat& input_blob, const Option& opt) const
    {
        return run(input_blob, input_blob, opt, true);
    }

    int RMSNorm_cuda::forward_adaln(const CudaMat& input_blob, const CudaMat& selector, const CudaMat& table, const CudaMat& bias,
                                    int branch, CudaMat& output_blob, const Option& opt) const
    {
        return run_adaln(input_blob, 0, selector, table, bias, branch, output_blob, opt);
    }

    int RMSNorm_cuda::forward_adaln_residual(const CudaMat& input_blob, const CudaMat& residual, const CudaMat& selector,
                                             const CudaMat& table, const CudaMat& bias, int branch, CudaMat& output_blob, const Option& opt) const
    {
        return run_adaln(input_blob, &residual, selector, table, bias, branch, output_blob, opt);
    }

    static bool adaln_matrix(const CudaMat& x, int w, int h)
    {
        return x.dims == 2 && x.gpu_data && x.elemsize == 2u && x.w == w && x.h == h
               && x.c == 1 && x.d == 1 && (size_t)w * h <= x.alloc_bytes / 2;
    }

    int RMSNorm_cuda::run_adaln(const CudaMat& input_blob, const CudaMat* residual, const CudaMat& selector, const CudaMat& table,
                                const CudaMat& bias, int branch, CudaMat& output_blob, const Option& opt) const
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
        const int ret = rmsnorm_adaln_cuda(input_blob, residual, selector, table, bias, branch, result, opt);
        if (ret != 0)
            return ret;
        output_blob = result;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA RMSNorm forward done");
        return 0;
    }

    int RMSNorm_cuda::run(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt, bool inplace) const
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
            const size_t channel_bytes = (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.elemsize;
            const cudaError_t status = cudaMemcpy2DAsync(copy.gpu_data, copy.cstep * copy.elemsize,
                                                         input_blob.gpu_data, input_blob.cstep * input_blob.elemsize,
                                                         channel_bytes, input_blob.c, cudaMemcpyDeviceToDevice, cudaStreamLegacy);
            if (status != cudaSuccess)
                return rmsnorm_cuda_error(path, cudaGetErrorString(status));
        }

        const int ret = rmsnorm_cuda_inplace(inplace ? output_blob : copy, opt, path);
        if (ret != 0)
            return ret;
        if (!inplace)
            output_blob = copy;
        NCNN_LOGE("  *  %s output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", path, output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA RMSNorm %s done", path);
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
