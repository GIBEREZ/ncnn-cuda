// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "prelu_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static bool prelu_cuda_shapes_match(const CudaMat& input_blob, const CudaMat& output_blob)
    {
        return output_blob.dims == input_blob.dims
               && output_blob.w == input_blob.w
               && output_blob.h == input_blob.h
               && output_blob.d == input_blob.d
               && output_blob.c == input_blob.c
               && output_blob.elemsize == input_blob.elemsize;
    }

    static size_t prelu_cuda_channel_size(const CudaMat& blob)
    {
        if (blob.dims == 1)
            return blob.w;
        if (blob.dims == 2)
            return (size_t)blob.w * blob.h;
        return (size_t)blob.w * blob.h * blob.d;
    }

    PReLU_cuda::PReLU_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;

        slope_value = 0.f;
    }

    int PReLU_cuda::load_param(const ParamDict& pd)
    {
        return PReLU::load_param(pd);
    }

    int PReLU_cuda::load_model(const ModelBin& mb)
    {
        int ret = PReLU::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA PReLU load_model failed to load slopes");
            return ret;
        }

        slope_value = slope_data[0];

        slope_data_gpu.release();
        return 0;
    }

    int PReLU_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        if (num_slope > 1)
        {
            cmd.record_upload(slope_data, slope_data_gpu, opt_upload);
            if (slope_data_gpu.empty())
            {
                NCNN_LOGE("  *  CUDA PReLU upload_model failed  slope_data upload failed");
                return -100;
            }
        }
        return 0;
    }

    int PReLU_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA PReLU forward  num_slope=%d", num_slope);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA PReLU forward failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA PReLU forward failed  expected FP32, FP16 or BF16 input with matching storage options");
            return -100;
        }

        if (output_blob.empty())
            output_blob.create_like(input_blob, opt.blob_cudaallocator);

        if (output_blob.empty() || output_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA PReLU forward failed  output allocation failed");
            return -100;
        }
        if (!prelu_cuda_shapes_match(input_blob, output_blob))
        {
            NCNN_LOGE("  *  CUDA PReLU forward failed  output_blob shape does not match input_blob");
            return -100;
        }
        if (output_blob.cstep < prelu_cuda_channel_size(output_blob))
        {
            NCNN_LOGE("  *  CUDA PReLU forward failed  output_blob cstep is too small");
            return -100;
        }
        if (output_blob.gpu_data == input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA PReLU forward failed  output_blob aliases input_blob");
            return -100;
        }

        if (num_slope > 1)
        {
            const int required_slope_count = input_blob.dims == 1 ? input_blob.w : input_blob.dims == 2 ? input_blob.h
                                                                                                        : input_blob.c;
            if (slope_data_gpu.empty() || slope_data_gpu.gpu_data == 0 || num_slope < required_slope_count || slope_data_gpu.total() < required_slope_count)
            {
                NCNN_LOGE("  *  CUDA PReLU forward failed  slope data does not cover the input layout");
                return -100;
            }
        }

        int ret = prelu_cuda(input_blob, output_blob, slope_data_gpu, num_slope, slope_value, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA PReLU forward failed  prelu_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA PReLU forward done");

        return 0;
    }

    int PReLU_cuda::forward_inplace(CudaMat& input_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA PReLU inplace  num_slope=%d", num_slope);

        if (input_blob.empty() || input_blob.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA PReLU inplace failed  input_blob is empty");
            return -100;
        }
        if (input_blob.elemsize != sizeof(float) && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
        {
            NCNN_LOGE("  *  CUDA PReLU inplace failed  expected FP32, FP16 or BF16 input with matching storage options");
            return -100;
        }

        if (num_slope > 1)
        {
            const int required_slope_count = input_blob.dims == 1 ? input_blob.w : input_blob.dims == 2 ? input_blob.h
                                                                                                        : input_blob.c;
            if (slope_data_gpu.empty() || slope_data_gpu.gpu_data == 0 || num_slope < required_slope_count || slope_data_gpu.total() < required_slope_count)
            {
                NCNN_LOGE("  *  CUDA PReLU inplace failed  slope data does not cover the input layout");
                return -100;
            }
        }

        int ret = prelu_cuda(input_blob, input_blob, slope_data_gpu, num_slope, slope_value, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA PReLU inplace failed  prelu_cuda returned %d", ret);
            return ret;
        }

        NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
        NCNN_LOGE("  *  CUDA PReLU inplace done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
