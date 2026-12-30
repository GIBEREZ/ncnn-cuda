// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolutiondepthwise3d_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <string.h>

namespace ncnn {

    DeconvolutionDepthWise3D_cuda::DeconvolutionDepthWise3D_cuda() : bf16_weights(false)
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    // The last channel of an external ModelBin view can end before its
    // nominal alignment padding. Copy only the logical values.
    static Mat retain_model(const Mat& data, int count)
    {
        if (data.refcount)
            return data;

        Mat owned(count, data.elemsize);
        if (owned.empty())
            return owned;
        const size_t bytes = (size_t)data.w * data.h * data.d * data.elemsize;
        for (int q = 0; q < data.c; ++q)
            memcpy((unsigned char*)owned.data + q * bytes, (const unsigned char*)data.data + q * data.cstep * data.elemsize, bytes);
        return owned;
    }

    int DeconvolutionDepthWise3D_cuda::load_model(const ModelBin& mb)
    {
        weight_blob.release();
        bias_blob.release();
        const int ret = DeconvolutionDepthWise3D::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  load_model returned %d", ret);
            return ret;
        }
        if (weight_data.n != 1 || weight_data.elempack != 1 || (weight_data.elemsize != 4u && weight_data.elemsize != 2u)
            || (int64_t)weight_data.w * weight_data.h * weight_data.d * weight_data.c != weight_data_size
            || (bias_term && (bias_data.n != 1 || bias_data.elempack != 1 || bias_data.elemsize != 4u
                              || (int64_t)bias_data.w * bias_data.h * bias_data.d * bias_data.c != num_output)))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  invalid filter or bias layout");
            return -1;
        }

        weight_data = retain_model(weight_data, weight_data_size);
        if (bias_term)
            bias_data = retain_model(bias_data, num_output);
        if (weight_data.empty() || (bias_term && bias_data.empty()))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  host model allocation failed");
            return -100;
        }
        return 0;
    }

    int DeconvolutionDepthWise3D_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        // Default Option enables packed FP16 as well. Explicit CUDA pack1
        // options select narrow filters, while ordinary FP32 calls retain FP32.
        Option upload = opt;
        upload.use_fp16_storage = opt.use_fp16_storage && !opt.use_bf16_storage
                                  && (!opt.use_fp16_packed || !opt.use_packing_layout || weight_data.elemsize == 2u);
        const bool narrow = opt.use_bf16_storage || upload.use_fp16_storage;
        if (!weight_blob.empty() && weight_blob.elemsize == (narrow ? 2u : 4u) && bf16_weights == opt.use_bf16_storage
            && (!bias_term || !bias_blob.empty()))
            return 0;
        if (weight_data.empty() || (weight_data.elemsize == 2u && (!narrow || (!weight_blob.empty() && bf16_weights != opt.use_bf16_storage))))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  missing or incompatible filter storage");
            return -1;
        }

        cmd.record_upload(weight_data, weight_blob, upload);
        if (bias_term)
        {
            Option full = opt;
            full.use_fp16_storage = full.use_bf16_storage = false;
            cmd.record_upload(bias_data, bias_blob, full);
        }
        if (weight_blob.empty() || (bias_term && bias_blob.empty()))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  filter or bias upload failed");
            return -100;
        }
        bf16_weights = opt.use_bf16_storage;
        if (opt.lightmode)
        {
            weight_data.release();
            bias_data.release();
        }
        return 0;
    }

    static bool output_axis(int input, int kernel, int dilation, int stride, int extra, int before, int after,
                            int requested, bool crop, int same, int& origin, int& size)
    {
        if (kernel <= 0 || stride <= 0 || dilation <= 0 || extra < 0)
            return false;
        const int64_t full = (int64_t)(input - 1) * stride + (int64_t)(kernel - 1) * dilation + 1 + extra;
        if (full > INT_MAX)
            return false;
        origin = 0;
        size = (int)full;
        if (crop)
        {
            if (before < 0 || after < 0 || full <= (int64_t)before + after)
                return false;
            origin = before;
            size -= before + after;
        }
        else if (requested > 0)
        {
            if (!same || requested > size)
                return false;
            const int cut = size - requested;
            origin = same == -233 ? cut / 2 : cut - cut / 2;
            size = requested;
        }
        return true;
    }

    int DeconvolutionDepthWise3D_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA DeconvolutionDepthWise3D forward  kernel=%dx%dx%d stride=%dx%dx%d group=%d bias=%d activation=%d",
                  kernel_w, kernel_h, kernel_d, stride_w, stride_h, stride_d, group, bias_term, activation_type);
        if (&input_blob == &output_blob || input_blob.empty() || input_blob.dims != 4
            || (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_fp16_storage && !opt.use_bf16_storage))))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  invalid input shape, alias or storage");
            return -1;
        }
        if (weight_blob.empty() || (bias_term && bias_blob.empty())
            || (weight_blob.elemsize == 2u && (bf16_weights != opt.use_bf16_storage || (!bf16_weights && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  missing or incompatible uploaded model");
            return -1;
        }
        if (group <= 0 || input_blob.c % group || num_output % group || num_output <= 0 || weight_data_size <= 0
            || kernel_w <= 0 || kernel_h <= 0 || kernel_d <= 0 || weight_data_size % num_output != 0
            || weight_data_size / num_output % kernel_w != 0
            || weight_data_size / num_output / kernel_w % kernel_h != 0
            || weight_data_size / num_output / kernel_w / kernel_h % kernel_d != 0
            || weight_data_size / num_output / kernel_w / kernel_h / kernel_d != input_blob.c / group)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  filter shape does not match input channels or groups");
            return -1;
        }
        if ((activation_type == 2 && activation_params.w < 1) || ((activation_type == 3 || activation_type == 6) && activation_params.w < 2))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  missing activation parameters");
            return -1;
        }

        const bool crop = pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0 || pad_front > 0 || pad_behind > 0;
        const bool upper = pad_left == -233 || pad_right == -233 || pad_top == -233 || pad_bottom == -233 || pad_front == -233 || pad_behind == -233;
        const bool lower = pad_left == -234 || pad_right == -234 || pad_top == -234 || pad_bottom == -234 || pad_front == -234 || pad_behind == -234;
        const int same = upper ? -233 : lower ? -234 : 0;
        const bool requested = output_w > 0 && output_h > 0 && output_d > 0;
        int left, outw, top, outh, front, outd;
        if (!output_axis(input_blob.w, kernel_w, dilation_w, stride_w, output_pad_right, pad_left, pad_right,
                         requested ? output_w : 0, crop, same, left, outw)
            || !output_axis(input_blob.h, kernel_h, dilation_h, stride_h, output_pad_bottom, pad_top, pad_bottom,
                         requested ? output_h : 0, crop, same, top, outh)
            || !output_axis(input_blob.d, kernel_d, dilation_d, stride_d, output_pad_behind, pad_front, pad_behind,
                         requested ? output_d : 0, crop, same, front, outd))
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  invalid output geometry");
            return -100;
        }

        output_blob.create(outw, outh, outd, num_output, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  output allocation failed");
            return -100;
        }

        const int ret = deconvolutiondepthwise3d_cuda(*this, input_blob, weight_blob, bias_blob, left, top, front, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward failed  deconvolutiondepthwise3d_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA DeconvolutionDepthWise3D forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
