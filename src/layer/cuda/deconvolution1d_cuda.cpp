// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution1d_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    Deconvolution1D_cuda::Deconvolution1D_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_packing = false;
        support_inplace = false;
        cublas_handle = 0;
    }

    Deconvolution1D_cuda::~Deconvolution1D_cuda()
    {
        if (cublas_handle)
        {
            deconvolution1d_cuda_destroy_cublas_handle(cublas_handle);
            cublas_handle = 0;
        }
    }

    int Deconvolution1D_cuda::load_param(const ParamDict& pd)
    {
        int ret = Deconvolution1D::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = true;
        support_packing = false;
        support_inplace = false;
        return 0;
    }

    int Deconvolution1D_cuda::load_model(const ModelBin& mb)
    {
        weight_blob.release();
        bias_blob.release();
        if (dynamic_weight)
            return 0;

        int ret = Deconvolution1D::load_model(mb);
        if (ret != 0)
            return ret;

        if (weight_data.elemsize != sizeof(float) || (bias_term && bias_data.elemsize != sizeof(float)))
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D load_model failed  only FP32 weights and bias are supported");
            return -100;
        }

        const int inch = weight_data_size / num_output / kernel_w;
        Mat weight_data_transposed(weight_data_size);
        if (weight_data_transposed.empty())
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D load_model failed  weight transform allocation failed");
            return -100;
        }

        const float* src = weight_data;
        float* dst = weight_data_transposed;
        for (int oc = 0; oc < num_output; oc++)
        {
            for (int q = 0; q < inch; q++)
            {
                for (int k = 0; k < kernel_w; k++)
                {
                    dst[((size_t)oc * kernel_w + k) * inch + q] = src[((size_t)oc * inch + q) * kernel_w + k];
                }
            }
        }

        weight_data = weight_data_transposed;
        return 0;
    }

    int Deconvolution1D_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (dynamic_weight)
            return 0;
        const int ret = deconvolution1d_cuda_create_cublas_handle(cublas_handle);
        if (ret != 0)
            return ret;

        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(weight_data, weight_blob, opt_upload);
        if (weight_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D upload_model failed  weight_data upload failed");
            return -100;
        }
        if (bias_term)
        {
            cmd.record_upload(bias_data, bias_blob, opt_upload);
            if (bias_blob.empty())
            {
                NCNN_LOGE("  *  CUDA Deconvolution1D upload_model failed  bias_data upload failed");
                return -100;
            }
        }
        if (opt.lightmode)
        {
            weight_data.release();
            bias_data.release();
        }
        return 0;
    }

    int Deconvolution1D_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE(
            "  *  Running CUDA Deconvolution1D forward  num_output=%d kernel_w=%d dilation_w=%d stride_w=%d pad_left=%d pad_right=%d output_pad_right=%d output_w=%d bias=%d activation=%d",
            num_output, kernel_w, dilation_w, stride_w, pad_left, pad_right, output_pad_right, output_w, bias_term, activation_type);

        if (dynamic_weight)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  single-input forward requires static weights");
            return -100;
        }

        if (input_blob.empty() || input_blob.gpu_data == 0 || (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  input empty or unsupported storage");
            return -100;
        }

        if (input_blob.dims != 1 && input_blob.dims != 2)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  unsupported input dims=%d", input_blob.dims);
            return -100;
        }

        const int inch = input_blob.dims == 2 ? input_blob.h : 1;
        if (inch <= 0 || (size_t)weight_data_size != (size_t)inch * num_output * kernel_w)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  weight size does not match input channels");
            return -100;
        }

        if (weight_blob.empty() || (bias_term && bias_blob.empty()) || !cublas_handle)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  model buffers are not ready");
            return -100;
        }

        float activation_param0 = activation_params.w >= 1 ? activation_params[0] : 0.f;
        float activation_param1 = activation_params.w >= 2 ? activation_params[1] : 0.f;
        int ret = deconvolution1d_cuda(
            input_blob,
            weight_blob,
            bias_blob,
            inch,
            num_output,
            kernel_w,
            dilation_w,
            stride_w,
            pad_left,
            pad_right,
            output_pad_right,
            output_w,
            activation_type,
            activation_param0,
            activation_param1,
            false,
            cublas_handle,
            cublas_mutex,
            output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  deconvolution1d_cuda returned %d", ret);
            return ret;
        }

        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  output allocation failed");
            return -100;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Deconvolution1D forward done");
        return 0;
    }

    int Deconvolution1D_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE(
            "  *  Running CUDA Deconvolution1D forward  dynamic_weight=%d dilation_w=%d stride_w=%d pad_left=%d pad_right=%d output_pad_right=%d output_w=%d bias=%d activation=%d",
            dynamic_weight, dilation_w, stride_w, pad_left, pad_right, output_pad_right, output_w, bias_term, activation_type);

        if (!dynamic_weight)
        {
            if (input_blobs.size() != 1)
            {
                NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  expected one input for static weights");
                return -100;
            }

            output_blobs.resize(1);
            return forward(input_blobs[0], output_blobs[0], cmd, opt);
        }

        if (input_blobs.size() < 2 || (bias_term && input_blobs.size() < 3))
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  dynamic weights require input, weight and configured bias");
            return -100;
        }

        const CudaMat& input_blob = input_blobs[0];
        const CudaMat& dynamic_weight_blob = input_blobs[1];
        CudaMat empty_bias;
        const CudaMat& dynamic_bias_blob = bias_term ? input_blobs[2] : empty_bias;

        if (input_blob.empty() || input_blob.gpu_data == 0 || (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_bf16_storage && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  dynamic input empty or unsupported storage");
            return -100;
        }

        if ((input_blob.dims != 1 && input_blob.dims != 2) || dynamic_weight_blob.dims != 3 || (dynamic_weight_blob.elemsize != 4u && dynamic_weight_blob.elemsize != input_blob.elemsize) || dynamic_weight_blob.empty() || dynamic_weight_blob.w <= 0 || dynamic_weight_blob.h <= 0 || dynamic_weight_blob.c <= 0)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  invalid dynamic input or weight tensor");
            return -100;
        }

        const int inch = input_blob.dims == 2 ? input_blob.h : 1;
        if (inch != dynamic_weight_blob.c || (bias_term && (dynamic_bias_blob.empty() || dynamic_bias_blob.elemsize != dynamic_weight_blob.elemsize || dynamic_bias_blob.w < dynamic_weight_blob.h)))
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  dynamic tensor shape mismatch");
            return -100;
        }

        float activation_param0 = activation_params.w >= 1 ? activation_params[0] : 0.f;
        float activation_param1 = activation_params.w >= 2 ? activation_params[1] : 0.f;

        output_blobs.resize(1);
        int ret = deconvolution1d_cuda(
            input_blob,
            dynamic_weight_blob,
            dynamic_bias_blob,
            inch,
            dynamic_weight_blob.h,
            dynamic_weight_blob.w,
            dilation_w,
            stride_w,
            pad_left,
            pad_right,
            output_pad_right,
            output_w,
            activation_type,
            activation_param0,
            activation_param1,
            true,
            cublas_handle,
            cublas_mutex,
            output_blobs[0], cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  deconvolution1d_cuda returned %d", ret);
            return ret;
        }

        if (output_blobs[0].empty())
        {
            NCNN_LOGE("  *  CUDA Deconvolution1D forward failed  output allocation failed");
            return -100;
        }

        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        NCNN_LOGE("  *  CUDA Deconvolution1D forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
