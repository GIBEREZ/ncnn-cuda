// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolutiondepthwise_cuda.h"

#if NCNN_CUDA

#if !defined(NDEBUG)
#define DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG(...) NCNN_LOGE(__VA_ARGS__)
#else
#define DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG(...) ((void)0)
#endif

namespace ncnn {

    DeconvolutionDepthWise_cuda::DeconvolutionDepthWise_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_packing = false;
    }

    int DeconvolutionDepthWise_cuda::load_param(const ParamDict& pd)
    {
        int ret = DeconvolutionDepthWise::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = true;
        support_packing = false;
        return 0;
    }

    int DeconvolutionDepthWise_cuda::load_model(const ModelBin& mb)
    {
        if (dynamic_weight)
            return 0;

        int ret = DeconvolutionDepthWise::load_model(mb);
        if (ret != 0)
            return ret;

        if (weight_data.elemsize != sizeof(float) || (bias_term && bias_data.elemsize != sizeof(float)))
            return -1;

        const int maxk = kernel_w * kernel_h;
        if (maxk <= 0 || group <= 0 || num_output % group != 0 || weight_data_size % num_output != 0)
            return -1;

        const int outch_g = num_output / group;
        if (outch_g <= 0 || weight_data_size % (outch_g * maxk * group) != 0)
            return -1;

        const int inch_g = weight_data_size / outch_g / maxk / group;
        if (inch_g <= 0 || (size_t)weight_data_size != (size_t)inch_g * outch_g * maxk * group)
            return -1;

        // Canonicalize static weights to the same [group][inch_g][outch_g][kh][kw]
        // order used by dynamic weights and the output-centric kernels.
        Mat weight_data_transposed(weight_data_size);
        if (weight_data_transposed.empty())
        {
            return deconvolutiondepthwise_cuda_error(-100, "weight workspace allocation failed");
        }

        float* dst = weight_data_transposed;
        const float* src = weight_data;
        for (int g = 0; g < group; g++)
        {
            for (int q = 0; q < inch_g; q++)
            {
                for (int p = 0; p < outch_g; p++)
                {
                    float* dstptr = dst + ((size_t)g * inch_g + q) * outch_g * maxk + (size_t)p * maxk;
                    const float* srcptr = src + ((size_t)g * outch_g + p) * inch_g * maxk + (size_t)q * maxk;
                    for (int k = 0; k < maxk; k++)
                        dstptr[k] = srcptr[k];
                }
            }
        }

        for (int i = 0; i < 2; i++)
        {
            weight16[i].release();
            bias16[i].release();
        }
        weight_blob = CudaMat(weight_data_transposed);
        if (weight_blob.empty())
        {
            return deconvolutiondepthwise_cuda_error(-100, "weight upload failed");
        }

        if (bias_term)
        {
            bias_blob = CudaMat(bias_data);
            if (bias_blob.empty())
            {
                return deconvolutiondepthwise_cuda_error(-100, "bias upload failed");
            }
        }

        return 0;
    }

    int DeconvolutionDepthWise_cuda::upload_model(const Option& opt)
    {
        (void)opt;
        return 0;
    }

    int DeconvolutionDepthWise_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG(
            "  *  Running CUDA DeconvolutionDepthWise forward  kernel=%dx%d dilation=%dx%d stride=%dx%d group=%d activation=%d",
            kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, group, activation_type);

        if (dynamic_weight)
            return deconvolutiondepthwise_cuda_error(-1, "dynamic model requires the vector input overload");
        const bool low_precision = input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        if (input_blob.empty() || (!low_precision && input_blob.elemsize != sizeof(float)))
            return deconvolutiondepthwise_cuda_error(-100, "empty input or unsupported storage");
        if (input_blob.dims != 2 && input_blob.dims != 3)
            return deconvolutiondepthwise_cuda_error(-100, "unsupported input dimensions");
        if (weight_blob.empty() || (bias_term && bias_blob.empty()))
            return deconvolutiondepthwise_cuda_error(-100, "weights or bias unavailable");

        const int inch = input_blob.dims == 3 ? input_blob.c : 1;
        if (inch <= 0 || group <= 0 || inch % group != 0 || num_output % group != 0)
            return -100;
        if ((size_t)weight_data_size != (size_t)inch * num_output / group * kernel_w * kernel_h)
            return -100;
        if ((activation_type == 2 && activation_params.w < 1) || ((activation_type == 3 || activation_type == 6) && activation_params.w < 2))
            return -1;

        if (low_precision)
        {
            const int ret = prepare_model16(opt.use_bf16_storage);
            if (ret != 0)
                return ret;
        }
        const int slot = opt.use_bf16_storage ? 1 : 0;
        const CudaMat& weights = low_precision ? weight16[slot] : weight_blob;
        const CudaMat& bias = low_precision ? bias16[slot] : bias_blob;

        int ret = deconvolutiondepthwise_cuda(input_blob, weights, bias, output_blob, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward failed  ret=%d", ret);
            return ret;
        }

        DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG(
            "  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG("  *  CUDA DeconvolutionDepthWise forward done");
        return 0;
    }

    int DeconvolutionDepthWise_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        if (!dynamic_weight)
        {
            if (input_blobs.empty())
                return deconvolutiondepthwise_cuda_error(-100, "missing input");

            output_blobs.resize(1);
            return forward(input_blobs[0], output_blobs[0], opt);
        }

        DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG(
            "  *  Running CUDA DeconvolutionDepthWise forward  dynamic=1 dilation=%dx%d stride=%dx%d group=%d activation=%d",
            dilation_w, dilation_h, stride_w, stride_h, group, activation_type);

        if (input_blobs.size() < 2 || (bias_term && input_blobs.size() < 3))
            return deconvolutiondepthwise_cuda_error(-100, "missing dynamic weights or bias");
        if ((activation_type == 2 && activation_params.w < 1) || ((activation_type == 3 || activation_type == 6) && activation_params.w < 2))
            return -1;

        int ret = deconvolutiondepthwise_cuda_dynamic(input_blobs, output_blobs, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward failed  ret=%d", ret);
            return ret;
        }

        DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG(
            "  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
            output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG("  *  CUDA DeconvolutionDepthWise forward done");
        return 0;
    }

} // namespace ncnn

#undef DECONVOLUTIONDEPTHWISE_CUDA_DEBUG_LOG

#endif // NCNN_CUDA
