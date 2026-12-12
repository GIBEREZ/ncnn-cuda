// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG
#define NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG 0
#endif

namespace ncnn {

    ConvolutionDepthWise_cuda::ConvolutionDepthWise_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int ConvolutionDepthWise_cuda::load_param(const ParamDict& pd)
    {
        int ret = ConvolutionDepthWise::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = !dynamic_weight || !int8_scale_term;
        support_fp16_storage = !int8_scale_term;
        support_bf16_storage = !int8_scale_term;
        return 0;
    }

    int ConvolutionDepthWise_cuda::load_model(const ModelBin& mb)
    {
        int ret = ConvolutionDepthWise::load_model(mb);
        if (ret != 0 || dynamic_weight)
            return ret;

#if NCNN_INT8
        if (int8_scale_term)
        {
            if (weight_data.elemsize != 1u)
                return -1;

            Mat descales(group);
            if (descales.empty())
                return -100;
            for (int g = 0; g < group; g++)
            {
                const float weight_scale = weight_data_int8_scales[g];
                descales[g] = weight_scale == 0.f ? 0.f : 1.f / (bottom_blob_int8_scales[g] * weight_scale);
            }
            descale_blob = CudaMat(descales);
            if (descale_blob.empty())
                return -100;
        }
        else
#endif // NCNN_INT8
            if (weight_data.elemsize != sizeof(float))
                return -1;

        // A ModelBin view can end at the serialized array boundary.
        Mat weights = weight_data.dims == 1 ? weight_data : weight_data.reshape(weight_data_size);
        if (weights.empty() || weights.w != weight_data_size)
            return -100;
        weights.cstep = weights.w;
        weight_fp16.release();
        weight_bf16.release();
        weight_blob = CudaMat(weights);
        if (weight_blob.empty())
            return -100;

        if (bias_term)
        {
            if (bias_data.elemsize != sizeof(float))
                return -1;

            Mat bias = bias_data.dims == 1 ? bias_data : bias_data.reshape(num_output);
            if (bias.empty() || bias.w != num_output)
                return -100;
            bias.cstep = bias.w;
            bias_blob = CudaMat(bias);
            if (bias_blob.empty())
                return -100;
        }
        else
            bias_blob.release();

        return 0;
    }

    int ConvolutionDepthWise_cuda::upload_model(const Option& /*opt*/)
    {
        return 0;
    }

    static int finish_convolutiondepthwise(int ret, const CudaMat& output_blob)
    {
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  convolutiondepthwise_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  output is empty");
            return -100;
        }
#if NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward done");
#endif
        return 0;
    }

    int ConvolutionDepthWise_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
#if NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA ConvolutionDepthWise forward  kernel=%dx%d stride=%dx%d dilation=%dx%d group=%d bias=%d activation=%d dynamic=%d int8_scale_term=%d",
                  kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, group, bias_term, activation_type, dynamic_weight, int8_scale_term);
#endif
        if (dynamic_weight || !support_cuda)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid static dispatch");
            return -1;
        }

        if (input_blob.elemsize != 2u || int8_scale_term || (!opt.use_fp16_storage && !opt.use_bf16_storage))
        {
            const int ret = convolutiondepthwise_cuda(*this, input_blob, weight_blob, bias_blob, descale_blob, output_blob, opt);
            return finish_convolutiondepthwise(ret, output_blob);
        }

        CudaMat weights;
        {
            MutexLockGuard guard(weight_mutex);
            CudaMat& packed = opt.use_bf16_storage ? weight_bf16 : weight_fp16;
            const int ret = convolutiondepthwise_prepare_weights16(weight_blob, packed, opt.use_bf16_storage);
            if (ret)
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  preparing 16-bit weights ret=%d", ret);
                return ret;
            }
            weights = packed;
        }
        const int ret = convolutiondepthwise_cuda(*this, input_blob, weights, bias_blob, descale_blob, output_blob, opt);
        return finish_convolutiondepthwise(ret, output_blob);
    }

    int ConvolutionDepthWise_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        if (input_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  missing input");
            return -100;
        }

        if (!dynamic_weight)
        {
            output_blobs.resize(1);
            return forward(input_blobs[0], output_blobs[0], opt);
        }

        if (!support_cuda || input_blobs.size() < (bias_term ? 3u : 2u))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  unsupported dynamic parameters or missing weights/bias");
            return -100;
        }

#if NCNN_CONVOLUTIONDEPTHWISE_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA ConvolutionDepthWise forward  kernel=%dx%d stride=%dx%d dilation=%dx%d group=%d bias=%d activation=%d dynamic=%d int8_scale_term=%d",
                  input_blobs[1].w, input_blobs[1].h, stride_w, stride_h, dilation_w, dilation_h, group, bias_term, activation_type, dynamic_weight, int8_scale_term);
#endif
        const CudaMat empty_bias;
        output_blobs.resize(1);
        const int ret = convolutiondepthwise_cuda(*this, input_blobs[0], input_blobs[1],
                                                  bias_term ? input_blobs[2] : empty_bias, empty_bias, output_blobs[0], opt);
        return finish_convolutiondepthwise(ret, output_blobs[0]);
    }

} // namespace ncnn

#endif // NCNN_CUDA
