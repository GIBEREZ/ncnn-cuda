// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise1d_cuda.h"

#if NCNN_CUDA

#include <cstdlib>

namespace ncnn {

    static bool convolutiondepthwise1d_cuda_debug_enabled()
    {
        static const bool enabled = std::getenv("NCNN_CONVOLUTIONDEPTHWISE1D_CUDA_DEBUG") != 0;
        return enabled;
    }

    ConvolutionDepthWise1D_cuda::ConvolutionDepthWise1D_cuda()
    {
        support_cuda = true;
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
        if (dynamic_weight)
            return 0;

        int ret = ConvolutionDepthWise1D::load_model(mb);
        if (ret != 0)
            return ret;

        if (weight_data.elemsize != sizeof(float) || (bias_term && bias_data.elemsize != sizeof(float)))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: only FP32 weights are supported");
            return -100;
        }

        weight_blob = CudaMat(weight_data);
        if (weight_blob.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: weight upload failed");
            return -100;
        }

        if (bias_term)
        {
            bias_blob = CudaMat(bias_data);
            if (bias_blob.empty())
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: bias upload failed");
                return -100;
            }
        }

        return 0;
    }

    int ConvolutionDepthWise1D_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& /*opt*/) const
    {
        if (dynamic_weight)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: dynamic weights require the multi-input forward path");
            return -1;
        }

        const bool debug = convolutiondepthwise1d_cuda_debug_enabled();
        if (debug)
        {
            NCNN_LOGE(
                "  *  Running CUDA ConvolutionDepthWise1D forward  kernel=%d stride=%d dilation=%d pad=%d,%d bias=%d group=%d activation=%d",
                kernel_w, stride_w, dilation_w, pad_left, pad_right, bias_term, group, activation_type);
        }

        const int ret = convolutiondepthwise1d_cuda_forward(
                              bottom_blob,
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
                              top_blob);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: execution failed ret=%d", ret);
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward done");
        }

        return 0;
    }

    int ConvolutionDepthWise1D_cuda::forward(const std::vector<CudaMat>& bottom_blobs, std::vector<CudaMat>& top_blobs, const Option& opt) const
    {
        if (!dynamic_weight)
        {
            if (bottom_blobs.empty())
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: input blob is missing");
                return -100;
            }

            top_blobs.resize(1);
            return forward(bottom_blobs[0], top_blobs[0], opt);
        }

        const bool debug = convolutiondepthwise1d_cuda_debug_enabled();
        if (debug)
        {
            NCNN_LOGE(
                "  *  Running CUDA ConvolutionDepthWise1D forward  dynamic=1 stride=%d dilation=%d pad=%d,%d bias=%d group=%d activation=%d",
                stride_w, dilation_w, pad_left, pad_right, bias_term, group, activation_type);
        }

        if (bottom_blobs.size() < 2 || (bias_term && bottom_blobs.size() < 3))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: dynamic weight or bias input is missing");
            return -100;
        }

        const CudaMat& bottom_blob = bottom_blobs[0];
        const CudaMat& dynamic_weight_blob = bottom_blobs[1];
        CudaMat empty_bias;
        const CudaMat& dynamic_bias_blob = bias_term ? bottom_blobs[2] : empty_bias;

        if (dynamic_weight_blob.empty() || dynamic_weight_blob.elemsize != sizeof(float))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: dynamic weights must be non-empty FP32");
            return -100;
        }
        if (bottom_blob.dims != 1 && bottom_blob.dims != 2)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: input dims=%d is unsupported", bottom_blob.dims);
            return -100;
        }

        const int channels = bottom_blob.dims == 2 ? bottom_blob.h : 1;
        if (channels <= 0 || channels % group != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: input channels=%d do not match group=%d", channels, group);
            return -100;
        }
        if (dynamic_weight_blob.dims != 3
                || dynamic_weight_blob.w <= 0
                || dynamic_weight_blob.h != channels / group
                || dynamic_weight_blob.c <= 0
                || dynamic_weight_blob.c % group != 0)
        {
            NCNN_LOGE(
                "  *  CUDA ConvolutionDepthWise1D forward error: dynamic weight shape w=%d,h=%d,c=%d,dims=%d is invalid",
                dynamic_weight_blob.w, dynamic_weight_blob.h, dynamic_weight_blob.c, dynamic_weight_blob.dims);
            return -100;
        }
        if (bias_term && (dynamic_bias_blob.empty() || dynamic_bias_blob.elemsize != sizeof(float) || dynamic_bias_blob.w != dynamic_weight_blob.c))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: dynamic bias must be non-empty FP32 with %d values", dynamic_weight_blob.c);
            return -100;
        }

        top_blobs.resize(1);
        const int ret = convolutiondepthwise1d_cuda_forward(
                              bottom_blob,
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
                              top_blobs[0]);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward error: dynamic execution failed ret=%d", ret);
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blobs[0].w, top_blobs[0].h, top_blobs[0].d, top_blobs[0].c, top_blobs[0].dims);
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise1D forward done");
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
