// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deformableconv2d_cuda.h"

#if NCNN_CUDA

#include <limits.h>
#include <string.h>

namespace ncnn {

    DeformableConv2D_cuda::DeformableConv2D_cuda() : bf16_weights(false)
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

    int DeformableConv2D_cuda::load_model(const ModelBin& mb)
    {
        weight_blob.release();
        bias_blob.release();
        const int ret = DeformableConv2D::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  load_model returned %d", ret);
            return ret;
        }
        if (weight_data.n != 1 || weight_data.elempack != 1 || (weight_data.elemsize != 4u && weight_data.elemsize != 2u)
            || (int64_t)weight_data.w * weight_data.h * weight_data.d * weight_data.c != weight_data_size
            || (bias_term && (bias_data.n != 1 || bias_data.elempack != 1 || bias_data.elemsize != 4u
                              || (int64_t)bias_data.w * bias_data.h * bias_data.d * bias_data.c != num_output)))
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  invalid filter or bias layout");
            return -1;
        }

        weight_data = retain_model(weight_data, weight_data_size);
        if (bias_term)
            bias_data = retain_model(bias_data, num_output);
        if (weight_data.empty() || (bias_term && bias_data.empty()))
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  host model allocation failed");
            return -100;
        }
        return 0;
    }

    int DeformableConv2D_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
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
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  missing or incompatible filter storage");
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
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  filter or bias upload failed");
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

    static int output_axis(int input, int kernel, int dilation, int stride, int before, int after)
    {
        if (kernel <= 0 || stride <= 0 || dilation <= 0)
            return 0;
        const int64_t span = (int64_t)input + before + after - 1 - (int64_t)(kernel - 1) * dilation;
        return span >= 0 && span < INT_MAX ? (int)(span / stride) + 1 : 0;
    }

    int DeformableConv2D_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA DeformableConv2D forward  kernel=%dx%d stride=%dx%d bias=%d activation=%d",
                  kernel_w, kernel_h, stride_w, stride_h, bias_term, activation_type);
        if ((input_blobs.size() != 2 && input_blobs.size() != 3) || output_blobs.empty() || &input_blobs == &output_blobs)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  expected data, offsets and optional mask with one output");
            return -1;
        }
        const CudaMat& input_blob = input_blobs[0];
        CudaMat& output_blob = output_blobs[0];
        if (input_blob.empty() || input_blob.dims != 3
            || (input_blob.elemsize != 4u && (input_blob.elemsize != 2u || (!opt.use_fp16_storage && !opt.use_bf16_storage))))
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  invalid input shape, alias or storage");
            return -1;
        }
        if (weight_blob.empty() || (bias_term && bias_blob.empty())
            || (weight_blob.elemsize == 2u && (bf16_weights != opt.use_bf16_storage || (!bf16_weights && !opt.use_fp16_storage))))
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  missing or incompatible uploaded model");
            return -1;
        }
        if (num_output <= 0 || weight_data_size <= 0
            || kernel_w <= 0 || kernel_h <= 0 || weight_data_size % num_output != 0
            || weight_data_size / num_output % kernel_w != 0
            || weight_data_size / num_output / kernel_w % kernel_h != 0
            || weight_data_size / num_output / kernel_w / kernel_h != input_blob.c)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  filter shape does not match input channels or groups");
            return -1;
        }
        if ((activation_type == 2 && activation_params.w < 1) || ((activation_type == 3 || activation_type == 6) && activation_params.w < 2))
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  missing activation parameters");
            return -1;
        }

        const int outw = output_axis(input_blob.w, kernel_w, dilation_w, stride_w, pad_left, pad_right);
        const int outh = output_axis(input_blob.h, kernel_h, dilation_h, stride_h, pad_top, pad_bottom);
        if (outw <= 0 || outh <= 0)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  invalid output geometry");
            return -100;
        }
        const CudaMat& offset = input_blobs[1];
        const int taps = kernel_w * kernel_h;
        if (offset.empty() || offset.dims != 3 || offset.w != outw || offset.h != outh
            || offset.c / 2 != taps || offset.c % 2 != 0 || offset.elemsize != input_blob.elemsize)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  offset must have two channels per kernel point at output resolution");
            return -1;
        }
        const CudaMat no_mask;
        const CudaMat& mask = input_blobs.size() == 3 ? input_blobs[2] : no_mask;
        if (input_blobs.size() == 3 && (mask.empty() || mask.dims != 3 || mask.w != outw || mask.h != outh
                                       || mask.c != taps || mask.elemsize != input_blob.elemsize))
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  mask must have one channel per kernel point at output resolution");
            return -1;
        }

        output_blob.create(outw, outh, num_output, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  output allocation failed");
            return -100;
        }

        const int ret = deformableconv2d_cuda(*this, input_blob, offset, mask, weight_blob, bias_blob, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeformableConv2D forward failed  deformableconv2d_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA DeformableConv2D forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
