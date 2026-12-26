// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise1d_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    ConvolutionDepthWise1D_cuda::ConvolutionDepthWise1D_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int ConvolutionDepthWise1D_cuda::load_param(const ParamDict& pd)
    {
        int ret = ConvolutionDepthWise1D::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = true;
        return 0;
    }

    int ConvolutionDepthWise1D_cuda::load_model(const ModelBin& mb)
    {
        weight_blob.release();
        bias_blob.release();
        if (dynamic_weight)
            return 0;

        int ret = ConvolutionDepthWise1D::load_model(mb);
        if (ret != 0)
            return ret;

        if (weight_data.elemsize != sizeof(float) || (bias_term && bias_data.elemsize != sizeof(float)))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D load_model failed  only FP32 weights are supported");
            return -100;
        }

        return 0;
    }

    int ConvolutionDepthWise1D_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (dynamic_weight)
            return 0;

        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(weight_data, weight_blob, opt_upload);
        if (weight_blob.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D upload_model failed  weight_data upload failed");
            return -100;
        }
        if (bias_term)
        {
            cmd.record_upload(bias_data, bias_blob, opt_upload);
            if (bias_blob.empty())
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D upload_model failed  bias_data upload failed");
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

    int ConvolutionDepthWise1D_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        if (dynamic_weight)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  dynamic weights require the multi-input forward path");
            return -1;
        }

        NCNN_LOGE(
            "  *  Running CUDA ConvolutionDepthWise1D forward  kernel=%d stride=%d dilation=%d pad=%d,%d bias=%d group=%d activation=%d",
            kernel_w, stride_w, dilation_w, pad_left, pad_right, bias_term, group, activation_type);

        const int ret = convolutiondepthwise1d_cuda(
            input_blob,
            weight_blob,
            bias_blob,
            num_output,
            kernel_w,
            stride_w,
            dilation_w,
            pad_left,
            pad_right,
            pad_value,
            bias_term,
            group,
            activation_type,
            activation_params,
            output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  convolutiondepthwise1d_cuda returned %d", ret);
            return ret;
        }

        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  output allocation failed");
            return -100;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward done");

        return 0;
    }

    int ConvolutionDepthWise1D_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        if (!dynamic_weight)
        {
            if (input_blobs.empty())
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  input blob is missing");
                return -100;
            }

            output_blobs.resize(1);
            return forward(input_blobs[0], output_blobs[0], cmd, opt);
        }

        NCNN_LOGE(
            "  *  Running CUDA ConvolutionDepthWise1D forward  dynamic=1 stride=%d dilation=%d pad=%d,%d bias=%d group=%d activation=%d",
            stride_w, dilation_w, pad_left, pad_right, bias_term, group, activation_type);

        if (input_blobs.size() < 2 || (bias_term && input_blobs.size() < 3))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  dynamic weight or bias input is missing");
            return -100;
        }

        const CudaMat& input_blob = input_blobs[0];
        const CudaMat& dynamic_weight_blob = input_blobs[1];
        CudaMat empty_bias;
        const CudaMat& dynamic_bias_blob = bias_term ? input_blobs[2] : empty_bias;

        if (dynamic_weight_blob.empty() || (dynamic_weight_blob.elemsize != 4u && dynamic_weight_blob.elemsize != input_blob.elemsize))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  empty dynamic weights or incompatible storage");
            return -100;
        }
        if (input_blob.dims != 1 && input_blob.dims != 2)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  input dims=%d is unsupported", input_blob.dims);
            return -100;
        }

        const int channels = input_blob.dims == 2 ? input_blob.h : 1;
        if (channels <= 0 || channels % group != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  input channels=%d do not match group=%d", channels, group);
            return -100;
        }
        if (dynamic_weight_blob.dims != 3
            || dynamic_weight_blob.w <= 0
            || dynamic_weight_blob.h != channels / group
            || dynamic_weight_blob.c <= 0
            || dynamic_weight_blob.c % group != 0)
        {
            NCNN_LOGE(
                "  *  CUDA ConvolutionDepthWise1D forward failed  dynamic weight shape w=%d,h=%d,c=%d,dims=%d is invalid",
                dynamic_weight_blob.w, dynamic_weight_blob.h, dynamic_weight_blob.c, dynamic_weight_blob.dims);
            return -100;
        }
        if (bias_term && (dynamic_bias_blob.empty() || dynamic_bias_blob.elemsize != dynamic_weight_blob.elemsize || dynamic_bias_blob.w != dynamic_weight_blob.c))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  dynamic bias must match weight storage and have %d values", dynamic_weight_blob.c);
            return -100;
        }

        output_blobs.resize(1);
        const int ret = convolutiondepthwise1d_cuda(
            input_blob,
            dynamic_weight_blob,
            dynamic_bias_blob,
            dynamic_weight_blob.c,
            dynamic_weight_blob.w,
            stride_w,
            dilation_w,
            pad_left,
            pad_right,
            pad_value,
            bias_term,
            group,
            activation_type,
            activation_params,
            output_blobs[0], cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  convolutiondepthwise1d_cuda returned %d", ret);
            return ret;
        }

        if (output_blobs[0].empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward failed  dynamic output allocation failed");
            return -100;
        }
        NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward done");

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
