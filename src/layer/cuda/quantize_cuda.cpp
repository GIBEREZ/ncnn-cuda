// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "quantize_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static bool quantize_cuda_output_matches(const CudaMat& output_blob, const CudaMat& input_blob)
    {
        return output_blob.dims == input_blob.dims
               && output_blob.w == input_blob.w
               && output_blob.h == input_blob.h
               && output_blob.d == input_blob.d
               && output_blob.c == input_blob.c
               && output_blob.elemsize == 1u;
    }

    static int quantize_cuda_scale_count(const CudaMat& input_blob)
    {
        if (input_blob.dims == 1)
            return 1;
        if (input_blob.dims == 2)
            return input_blob.h;
        if (input_blob.dims == 3 || input_blob.dims == 4)
            return input_blob.c;

        return 0;
    }

    Quantize_cuda::Quantize_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Quantize_cuda::load_model(const ModelBin& mb)
    {
        const int ret = Quantize::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Quantize load_model failed to load scale data");
            return ret;
        }

        scale_data_gpu.release();
        return 0;
    }

    int Quantize_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        if (scale_data_size > 1)
        {
            cmd.record_upload(scale_data, scale_data_gpu, opt_upload);
            if (scale_data_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA Quantize upload_model failed  scale_data upload failed");
                return -100;
            }
        }
        return 0;
    }

    int Quantize_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        const float scale_value = scale_data.empty() ? 1.f : scale_data[0];

        NCNN_LOGE("  *  Running CUDA Quantize forward  scale_data_size=%d scale=%.8g", scale_data_size, scale_value);

        if (input_blob.empty() || input_blob.gpu_data == 0 || input_blob.dims < 1 || input_blob.dims > 4)
        {
            NCNN_LOGE("  *  CUDA Quantize forward failed  input_blob is empty or has an invalid rank");
            return -100;
        }
        if (input_blob.elemsize != sizeof(float)
            && !(input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Quantize forward failed  unsupported input storage type");
            return -100;
        }

        const int layout_scale_count = quantize_cuda_scale_count(input_blob);
        if (scale_data_size != 1 && scale_data_size != layout_scale_count)
        {
            NCNN_LOGE("  *  CUDA Quantize forward failed  scale data does not cover the input layout");
            return -100;
        }
        if (scale_data.empty())
        {
            NCNN_LOGE("  *  CUDA Quantize forward failed  scale data is empty");
            return -100;
        }
        if (scale_data_size > 1 && (scale_data_gpu.empty() || scale_data_gpu.gpu_data == 0 || scale_data_gpu.total() < scale_data_size))
        {
            NCNN_LOGE("  *  CUDA Quantize forward failed  GPU scale data is unavailable");
            return -100;
        }

        if (!quantize_cuda_output_matches(output_blob, input_blob) || output_blob.allocator != opt.blob_cudaallocator
            || output_blob.gpu_data == input_blob.gpu_data)
        {
            if (input_blob.dims == 1)
                output_blob.create(input_blob.w, (size_t)1u, opt.blob_cudaallocator);
            if (input_blob.dims == 2)
                output_blob.create(input_blob.w, input_blob.h, (size_t)1u, opt.blob_cudaallocator);
            if (input_blob.dims == 3)
                output_blob.create(input_blob.w, input_blob.h, input_blob.c, (size_t)1u, opt.blob_cudaallocator);
            if (input_blob.dims == 4)
                output_blob.create(input_blob.w, input_blob.h, input_blob.d, input_blob.c, (size_t)1u, opt.blob_cudaallocator);
        }

        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Quantize forward failed  could not allocate output_blob");
            return -100;
        }

        const int ret = quantize_cuda(input_blob, output_blob, scale_data_gpu, scale_data_size, scale_value, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Quantize forward failed  quantize_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Quantize forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
