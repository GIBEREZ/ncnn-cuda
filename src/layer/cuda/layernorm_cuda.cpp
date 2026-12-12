// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "layernorm_cuda.h"

#if NCNN_CUDA
namespace ncnn {

    int layernorm_cuda_error(const char* path, const char* reason, int code)
    {
#if NCNN_STDIO && defined(NDEBUG)
        // Release builds compile out NCNN_LOGE.
        fprintf(stderr, "  *  CUDA LayerNorm %s failed  %s\n", path, reason);
#else
        NCNN_LOGE("  *  CUDA LayerNorm %s failed  %s", path, reason);
#endif
        return code;
    }

    LayerNorm_cuda::LayerNorm_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int LayerNorm_cuda::load_model(const ModelBin& mb)
    {
        const int ret = LayerNorm::load_model(mb);
        if (ret != 0)
            return ret;

        gamma_data_cuda.release();
        beta_data_cuda.release();

        if (!affine)
            return 0;

        if (gamma_data.elemsize != sizeof(float) || beta_data.elemsize != sizeof(float))
            return layernorm_cuda_error("load_model", "invalid affine weights");
        if (gamma_data.w < affine_size || beta_data.w < affine_size)
            return layernorm_cuda_error("load_model", "invalid affine weights");

        gamma_data_cuda.create(affine_size);
        beta_data_cuda.create(affine_size);
        if (!gamma_data_cuda.gpu_data || !beta_data_cuda.gpu_data)
            return layernorm_cuda_error("load_model", "device weight allocation failed", -100);

        const size_t bytes = affine_size * sizeof(float);
        if (cudaMemcpy(gamma_data_cuda.gpu_data, gamma_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess
            || cudaMemcpy(beta_data_cuda.gpu_data, beta_data.data, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
            return layernorm_cuda_error("load_model", "weight upload failed");

        return 0;
    }

    int LayerNorm_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        return run(input_blob, output_blob, opt, false);
    }

    int LayerNorm_cuda::forward_inplace(CudaMat& input_blob, const Option& opt) const
    {
        return run(input_blob, input_blob, opt, true);
    }

    int LayerNorm_cuda::run(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt, bool inplace) const
    {
        const char* path = inplace ? "inplace" : "forward";
#if NCNN_LAYERNORM_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA LayerNorm %s  affine_size=%d eps=%g affine=%d elemsize=%zu bf16=%d fp16=%d fp16a=%d", path, affine_size, eps, affine, input_blob.elemsize, opt.use_bf16_storage, opt.use_fp16_storage, opt.use_fp16_arithmetic);
#endif
        if (input_blob.empty() || !input_blob.gpu_data)
            return layernorm_cuda_error(path, "empty input");

        CudaMat copy;
        if (!inplace)
        {
            copy.create_like(input_blob, opt.blob_cudaallocator);
            if (copy.empty())
                return layernorm_cuda_error(path, "output allocation failed", -100);
            const size_t channel_bytes = (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.elemsize;
            const cudaError_t status = cudaMemcpy2DAsync(copy.gpu_data, copy.cstep * copy.elemsize,
                                                         input_blob.gpu_data, input_blob.cstep * input_blob.elemsize,
                                                         channel_bytes, input_blob.c, cudaMemcpyDeviceToDevice, cudaStreamLegacy);
            if (status != cudaSuccess)
                return layernorm_cuda_error(path, cudaGetErrorString(status));
        }

        const int ret = layernorm_cuda_inplace(inplace ? output_blob : copy, opt, path);
        if (ret != 0)
            return ret;
        if (!inplace)
            output_blob = copy;
#if NCNN_LAYERNORM_CUDA_DEBUG
        NCNN_LOGE("  *  %s output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", path, output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA LayerNorm %s done", path);
#endif
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
