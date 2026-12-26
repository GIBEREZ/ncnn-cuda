// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "requantize_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static int requantize_cuda_required_data_count(int dims, const CudaMat& input_blob)
    {
        if (dims == 1)
            return 1;
        if (dims == 2)
            return input_blob.h;
        if (dims == 3 || dims == 4)
            return input_blob.c;
        return 0;
    }

    static int requantize_cuda_create_output(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt)
    {
        if (output_blob.empty() || output_blob.allocator != opt.blob_cudaallocator)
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
            return -100;

        if (output_blob.dims != input_blob.dims
            || output_blob.w != input_blob.w
            || output_blob.h != input_blob.h
            || output_blob.d != input_blob.d
            || output_blob.c != input_blob.c
            || output_blob.elemsize != 1u)
            return -100;

        return 0;
    }

    Requantize_cuda::Requantize_cuda()
    {
        support_cuda = true;

        scale_in_value = 1.f;
        scale_out_value = 1.f;
        bias_value = 0.f;
        activation_param0 = 0.f;
        activation_param1 = 0.f;
    }

    int Requantize_cuda::load_model(const ModelBin& mb)
    {
        int ret = Requantize::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Requantize load_model failed to load requantize data");
            return ret;
        }

        scale_in_value = scale_in_data[0];
        scale_out_value = scale_out_data[0];
        bias_value = bias_data_size ? bias_data[0] : 0.f;
        activation_param0 = activation_params.w > 0 ? activation_params[0] : 0.f;
        activation_param1 = activation_params.w > 1 ? activation_params[1] : 0.f;

        scale_in_data_gpu.release();
        scale_out_data_gpu.release();
        bias_data_gpu.release();
        return 0;
    }

    int Requantize_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        if (scale_in_data_size > 1)
        {
            cmd.record_upload(scale_in_data, scale_in_data_gpu, opt_upload);
            if (scale_in_data_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA Requantize upload_model failed  scale_in_data upload failed");
                return -100;
            }
        }
        if (scale_out_data_size > 1)
        {
            cmd.record_upload(scale_out_data, scale_out_data_gpu, opt_upload);
            if (scale_out_data_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA Requantize upload_model failed  scale_out_data upload failed");
                return -100;
            }
        }
        if (bias_data_size > 1)
        {
            cmd.record_upload(bias_data, bias_data_gpu, opt_upload);
            if (bias_data_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA Requantize upload_model failed  bias_data upload failed");
                return -100;
            }
        }
        return 0;
    }

    int Requantize_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Requantize forward  scale_in_data_size=%d scale_out_data_size=%d bias_data_size=%d activation_type=%d",
                  scale_in_data_size, scale_out_data_size, bias_data_size, activation_type);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != 4u)
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  only INT32 input is supported");
            return -100;
        }

        const int required_data_count = requantize_cuda_required_data_count(input_blob.dims, input_blob);
        if (required_data_count <= 0 || scale_in_data_size <= 0 || scale_out_data_size <= 0 || bias_data_size < 0)
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  the input dimensions or parameter sizes are invalid");
            return -100;
        }
        if (scale_in_data_size > 1 && (scale_in_data_gpu.empty() || scale_in_data_gpu.total() < required_data_count))
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  scale_in_data does not cover the input layout");
            return -100;
        }
        if (scale_out_data_size > 1 && (scale_out_data_gpu.empty() || scale_out_data_gpu.total() < required_data_count))
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  scale_out_data does not cover the input layout");
            return -100;
        }
        if (bias_data_size > 1 && (bias_data_gpu.empty() || bias_data_gpu.total() < required_data_count))
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  bias_data does not cover the input layout");
            return -100;
        }
        if (activation_type < 0 || activation_type > 6)
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  activation_type is invalid");
            return -100;
        }
        if ((activation_type == 2 && activation_params.w < 1)
            || ((activation_type == 3 || activation_type == 6) && activation_params.w < 2))
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  activation_params are incomplete");
            return -100;
        }

        int ret = requantize_cuda_create_output(input_blob, output_blob, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  could not create or validate output_blob");
            return ret;
        }

        int segment_count = 1;
        int segment_size = input_blob.w;
        size_t input_stride = input_blob.w;
        size_t output_stride = output_blob.w;

        if (input_blob.dims == 2)
        {
            segment_count = input_blob.h;
            segment_size = input_blob.w;
            input_stride = input_blob.w;
            output_stride = output_blob.w;
        }
        if (input_blob.dims == 3 || input_blob.dims == 4)
        {
            segment_count = input_blob.c;
            segment_size = input_blob.w * input_blob.h * input_blob.d;
            input_stride = input_blob.cstep;
            output_stride = output_blob.cstep;
        }

        ret = requantize_cuda(input_blob, output_blob,
                              scale_in_data_gpu, scale_out_data_gpu, bias_data_gpu,
                              scale_in_data_size, scale_out_data_size, bias_data_size,
                              scale_in_value, scale_out_value, bias_value,
                              activation_type, activation_param0, activation_param1,
                              segment_count, segment_size, input_stride, output_stride, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Requantize forward failed  requantize_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Requantize forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
