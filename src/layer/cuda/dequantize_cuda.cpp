// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "dequantize_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Dequantize_cuda::Dequantize_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Dequantize_cuda::load_model(const ModelBin& mb)
    {
        int ret = Dequantize::load_model(mb);
        if (ret != 0)
            return ret;

        scale_data_gpu.release();
        bias_data_gpu.release();
        return 0;
    }

    int Dequantize_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        if (scale_data_size > 1)
        {
            cmd.record_upload(scale_data, scale_data_gpu, opt_upload);
            if (scale_data_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA Dequantize upload_model failed  scale_data upload failed");
                return -100;
            }
        }
        if (bias_data_size > 1)
        {
            cmd.record_upload(bias_data, bias_data_gpu, opt_upload);
            if (bias_data_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA Dequantize upload_model failed  bias_data upload failed");
                return -100;
            }
        }
        return 0;
    }

    int Dequantize_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Dequantize forward  scale_data_size=%d bias_data_size=%d", scale_data_size, bias_data_size);

        if (input_blob.empty() || input_blob.gpu_data == nullptr || input_blob.elemsize != sizeof(int))
        {
            NCNN_LOGE("  *  CUDA Dequantize forward failed  input_blob must be non-empty INT32");
            return -100;
        }

        if (input_blob.dims < 1 || input_blob.dims > 4 || scale_data.empty() || (bias_data_size && bias_data.empty()))
        {
            NCNN_LOGE("  *  CUDA Dequantize forward failed  invalid rank or missing scale/bias");
            return -100;
        }

        const size_t elemsize = opt.use_bf16_storage || opt.use_fp16_storage ? 2u : sizeof(float);
        const bool reuse = output_blob.dims == input_blob.dims && output_blob.w == input_blob.w
                           && output_blob.h == input_blob.h && output_blob.d == input_blob.d
                           && output_blob.c == input_blob.c && output_blob.elemsize == elemsize
                           && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data
                           && output_blob.gpu_data != input_blob.gpu_data;
        if (!reuse)
        {
            if (input_blob.dims == 1)
                output_blob.create(input_blob.w, elemsize, opt.blob_cudaallocator);
            else if (input_blob.dims == 2)
                output_blob.create(input_blob.w, input_blob.h, elemsize, opt.blob_cudaallocator);
            else if (input_blob.dims == 3)
                output_blob.create(input_blob.w, input_blob.h, input_blob.c, elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(input_blob.w, input_blob.h, input_blob.d, input_blob.c, elemsize, opt.blob_cudaallocator);
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Dequantize forward failed  output allocation failed");
            return -100;
        }

        const float scale_value = scale_data_size == 1 ? scale_data[0] : 1.f;
        const float bias_value = bias_data_size == 1 ? bias_data[0] : 0.f;

        const int ret = dequantize_cuda(input_blob, output_blob, scale_data_gpu, scale_data_size, scale_value,
                                        bias_data_gpu, bias_data_size, bias_value, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Dequantize forward failed  dequantize_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Dequantize forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
