// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolutiondepthwise_cuda.h"

#if NCNN_CUDA

#include <climits>
#include <cmath>
#include <cstring>

namespace ncnn {

    DeconvolutionDepthWise_cuda::DeconvolutionDepthWise_cuda()
    {
        weight_storage = Unprepared;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_packing = false;
    }

    int DeconvolutionDepthWise_cuda::load_param(const ParamDict& pd)
    {
        one_blob_only = true;
        int ret = DeconvolutionDepthWise::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = true;
        support_packing = false;
        return 0;
    }

    static int keep_model_data(Mat& data, int count)
    {
        if (data.empty() || data.n != 1 || data.elempack != 1 || (data.elemsize != 4u && data.elemsize != 2u)
            || (size_t)data.w * data.h * data.d * data.c != (size_t)count)
            return deconvolutiondepthwise_cuda_error(-1, "invalid pack1 model data");

        if (data.dims != 1)
            data = data.reshape(count);
        if (data.empty())
            return deconvolutiondepthwise_cuda_error(-100, "flattening model data failed");

        // A ModelBin view may expire before create_pipeline. Its final element
        // can be at the end of a mapping, with no readable alignment padding.
        if (!data.refcount)
        {
            Mat copy(count, data.elemsize);
            if (copy.empty())
                return deconvolutiondepthwise_cuda_error(-100, "model data allocation failed");
            memcpy(copy.data, data.data, (size_t)count * data.elemsize);
            data = copy;
        }
        return 0;
    }

    int DeconvolutionDepthWise_cuda::load_model(const ModelBin& mb)
    {
        weight_storage = Unprepared;
        weight_blob.release();
        bias_blob.release();
        weight_data.release();
        bias_data.release();
        if (dynamic_weight)
            return 0;

        if (kernel_w <= 0 || kernel_h <= 0 || kernel_w > INT_MAX / kernel_h
            || group <= 0 || num_output <= 0 || num_output % group != 0 || weight_data_size <= 0
            || weight_data_size % num_output != 0 || weight_data_size / num_output % (kernel_w * kernel_h) != 0)
            return deconvolutiondepthwise_cuda_error(-1, "invalid static weight dimensions");

        int ret = DeconvolutionDepthWise::load_model(mb);
        if (ret == 0)
            ret = keep_model_data(weight_data, weight_data_size);
        if (ret == 0 && bias_term)
            ret = keep_model_data(bias_data, num_output);
        if (ret != 0)
        {
            weight_data.release();
            bias_data.release();
            return ret;
        }

        // Dynamic kernels index [group][inch_g][outch_g][kh][kw]. A true
        // depthwise filter already has that layout, including H3 audio filters.
        const int maxk = kernel_w * kernel_h;
        const int inch_g = weight_data_size / num_output / maxk;
        const int outch_g = num_output / group;
        if (inch_g == 1 || outch_g == 1)
            return 0;

        Mat transposed(weight_data_size, weight_data.elemsize);
        if (transposed.empty())
            return deconvolutiondepthwise_cuda_error(-100, "weight workspace allocation failed");

        const size_t kernel_bytes = (size_t)maxk * weight_data.elemsize;
        const unsigned char* src = weight_data;
        unsigned char* dst = transposed;
        for (int g = 0; g < group; g++)
        {
            for (int q = 0; q < inch_g; q++)
            {
                for (int p = 0; p < outch_g; p++)
                {
                    memcpy(dst, src + ((size_t)(g * outch_g + p) * inch_g + q) * kernel_bytes, kernel_bytes);
                    dst += kernel_bytes;
                }
            }
        }
        weight_data = transposed;
        return 0;
    }

    DeconvolutionDepthWise_cuda::Storage DeconvolutionDepthWise_cuda::pipeline_storage(const Option& opt)
    {
        if (opt.use_bf16_storage)
            return WeightBF16;
        // FP16 storage is on by default. Only an explicit pack1 pipeline
        // requests FP16 static weights before the input type is known.
        if (opt.use_fp16_storage && !opt.use_packing_layout && !opt.use_fp16_packed)
            return WeightFP16;
        return WeightFP32;
    }

    static unsigned short deconvolutiondepthwise_fp16_weight(float value)
    {
        // Preserve FP16 subnormals expanded by ModelBin, as in Gemm.
        const float magnitude = std::fabs(value);
        if (magnitude > 0.f && magnitude < 1.f / 16384.f)
            return (value < 0.f ? 0x8000u : 0u) | (unsigned short)(magnitude * 16777216.f + 0.5f);

        return float32_to_float16(value);
    }

    static int upload_model_data(const Mat& data, CudaMat& device, bool narrow, bool bf16)
    {
        if (data.empty() || (!narrow && data.elemsize != 4u))
            return deconvolutiondepthwise_cuda_error(-1, "missing or incompatible model storage");

        Mat host = data;
        if (narrow && data.elemsize == 4u)
        {
            host.create(data.w, (size_t)2u);
            if (host.empty())
                return deconvolutiondepthwise_cuda_error(-100, "16-bit model staging allocation failed");
            unsigned short* dst = host;
            for (int i = 0; i < data.w; i++)
                dst[i] = bf16 ? float32_to_bfloat16(data[i]) : deconvolutiondepthwise_fp16_weight(data[i]);
        }
        host.cstep = host.w;
        device = CudaMat(host);
        if (device.empty() || !device.gpu_data)
            return deconvolutiondepthwise_cuda_error(-100, "model upload failed");
        return 0;
    }

    int DeconvolutionDepthWise_cuda::prepare_model(Storage storage) const
    {
        if (weight_storage == storage)
            return 0;
        if (weight_storage != Unprepared && (weight_data.empty() || weight_data.elemsize == 2u || bias_data.elemsize == 2u))
            return deconvolutiondepthwise_cuda_error(-1, "reload the model to change its weight storage");

        CudaMat weights;
        CudaMat bias;
        int ret = upload_model_data(weight_data, weights, storage != WeightFP32, storage == WeightBF16);
        if (ret == 0 && bias_term)
            ret = upload_model_data(bias_data, bias, storage != WeightFP32, storage == WeightBF16);
        if (ret != 0)
            return ret;

        weight_blob = weights;
        bias_blob = bias;
        weight_storage = storage;
        return 0;
    }

    int DeconvolutionDepthWise_cuda::create_pipeline(const Option& opt)
    {
        if (dynamic_weight)
            return 0;
        const int ret = prepare_model(pipeline_storage(opt));
        if (ret != 0)
            return ret;
        weight_data.release();
        bias_data.release();
        return 0;
    }

    int DeconvolutionDepthWise_cuda::upload_model(const Option& opt)
    {
        return create_pipeline(opt);
    }

    int DeconvolutionDepthWise_cuda::run(const CudaMat& input_blob, const CudaMat& weights, const CudaMat& bias, CudaMat& output_blob, const Option& opt) const
    {
        if ((activation_type == 2 && activation_params.w < 1) || ((activation_type == 3 || activation_type == 6) && activation_params.w < 2))
            return deconvolutiondepthwise_cuda_error(-1, "missing activation parameters");

        const int w = input_blob.w;
        const int h = input_blob.h;
        const int kernel_w = dynamic_weight ? weights.w : this->kernel_w;
        const int kernel_h = dynamic_weight ? weights.h : this->kernel_h;
        const int outch = dynamic_weight ? weights.d * group : num_output;
        const size_t bytes = input_blob.elemsize;
        if (w <= 0 || h <= 0 || kernel_w <= 0 || kernel_h <= 0 || dilation_w <= 0 || dilation_h <= 0 || stride_w <= 0 || stride_h <= 0)
            return deconvolutiondepthwise_cuda_error(-100, "invalid output size or padding");

        const long long kernel_extent_w = (long long)dilation_w * (kernel_w - 1) + 1;
        const long long kernel_extent_h = (long long)dilation_h * (kernel_h - 1) + 1;
        const long long raw_w = (long long)(w - 1) * stride_w + kernel_extent_w + output_pad_right;
        const long long raw_h = (long long)(h - 1) * stride_h + kernel_extent_h + output_pad_bottom;
        if (raw_w <= 0 || raw_h <= 0 || raw_w > INT_MAX || raw_h > INT_MAX)
            return deconvolutiondepthwise_cuda_error(-100, "invalid output size or padding");

        int out_w = (int)raw_w;
        int out_h = (int)raw_h;
        int crop_left = 0;
        int crop_top = 0;

        if (pad_left > 0 || pad_right > 0 || pad_top > 0 || pad_bottom > 0)
        {
            if (pad_left < 0 || pad_right < 0 || pad_top < 0 || pad_bottom < 0)
                return deconvolutiondepthwise_cuda_error(-100, "invalid output size or padding");

            if (raw_w <= (long long)pad_left + pad_right || raw_h <= (long long)pad_top + pad_bottom)
                return deconvolutiondepthwise_cuda_error(-100, "padding removes the full output");
            out_w = (int)raw_w - pad_left - pad_right;
            out_h = (int)raw_h - pad_top - pad_bottom;
            crop_left = pad_left;
            crop_top = pad_top;
        }
        else if (output_w > 0 && output_h > 0)
        {
            const int wcut = (int)raw_w - output_w;
            const int hcut = (int)raw_h - output_h;
            if (wcut < 0 || hcut < 0)
                return deconvolutiondepthwise_cuda_error(-100, "invalid output size or padding");

            out_w = output_w;
            out_h = output_h;
            if (pad_left == -233 || pad_right == -233 || pad_top == -233 || pad_bottom == -233)
            {
                crop_left = wcut / 2;
                crop_top = hcut / 2;
            }
            else if (pad_left == -234 || pad_right == -234 || pad_top == -234 || pad_bottom == -234)
            {
                crop_left = wcut - wcut / 2;
                crop_top = hcut - hcut / 2;
            }
            else
            {
                return deconvolutiondepthwise_cuda_error(-100, "invalid output size or padding");
            }
        }

        if ((long long)out_w * out_h > INT_MAX / outch)
            return deconvolutiondepthwise_cuda_error(-100, "output tensor too large");

        const bool reuse = !output_blob.empty() && output_blob.gpu_data
                           && output_blob.allocator == opt.blob_cudaallocator
                           && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1
                           && output_blob.gpu_data != input_blob.gpu_data
                           && output_blob.gpu_data != weights.gpu_data
                           && output_blob.gpu_data != bias.gpu_data
                           && output_blob.elemsize == bytes
                           && output_blob.w == out_w && output_blob.h == out_h
                           && output_blob.c == outch && output_blob.dims == 3;
        CudaMat new_output;
        CudaMat& output = reuse ? output_blob : new_output;
        if (!reuse)
        {
            output.create(out_w, out_h, outch, bytes, opt.blob_cudaallocator);
            if (output.empty() || !output.gpu_data)
                return deconvolutiondepthwise_cuda_error(-100, "output allocation failed");
        }

        const int ret = deconvolutiondepthwise_cuda(*this, input_blob, weights, bias, output, crop_left, crop_top, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward failed  deconvolutiondepthwise_cuda returned %d", ret);
            return ret;
        }
        if (!reuse)
            output_blob = output;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA DeconvolutionDepthWise forward done");
        return 0;
    }

    static bool valid_input(const CudaMat& input_blob, const Option& opt)
    {
        return !input_blob.empty() && input_blob.gpu_data && (input_blob.dims == 2 || input_blob.dims == 3)
               && (input_blob.elemsize == 4u || (input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage)));
    }

    int DeconvolutionDepthWise_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA DeconvolutionDepthWise forward  kernel=%dx%d dilation=%dx%d stride=%dx%d group=%d activation=%d",
                  kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, group, activation_type);

        if (dynamic_weight)
            return deconvolutiondepthwise_cuda_error(-1, "dynamic model requires the vector input overload");
        if (!valid_input(input_blob, opt))
            return deconvolutiondepthwise_cuda_error(-100, "empty input or unsupported dimensions or storage");

        const int inch = input_blob.dims == 3 ? input_blob.c : 1;
        if (inch <= 0 || group <= 0 || inch % group != 0 || num_output <= 0 || num_output % group != 0
            || (size_t)weight_data_size != (size_t)(inch / group) * num_output * kernel_w * kernel_h)
            return deconvolutiondepthwise_cuda_error(-100, "filter does not match the input channels");

        // Direct callers can omit create_pipeline. Keep the selected data alive
        // across concurrent calls that request a different precision.
        if (!weight_data.empty())
        {
            CudaMat weights;
            CudaMat bias;
            {
                MutexLockGuard guard(weight_mutex);
                const int ret = prepare_model(pipeline_storage(opt));
                if (ret != 0)
                    return ret;
                weights = weight_blob;
                bias = bias_blob;
            }
            return run(input_blob, weights, bias, output_blob, opt);
        }

        if (weight_storage == Unprepared || weight_blob.empty() || (bias_term && bias_blob.empty()))
            return deconvolutiondepthwise_cuda_error(-100, "weights or bias unavailable");
        if (weight_storage != WeightFP32)
        {
            if (input_blob.elemsize == 2u && opt.use_bf16_storage != (weight_storage == WeightBF16))
                return deconvolutiondepthwise_cuda_error(-1, "incompatible pipeline and input storage");

            Option execution = opt;
            execution.use_bf16_storage = weight_storage == WeightBF16;
            execution.use_fp16_storage = weight_storage == WeightFP16;
            return run(input_blob, weight_blob, bias_blob, output_blob, execution);
        }

        return run(input_blob, weight_blob, bias_blob, output_blob, opt);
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

        NCNN_LOGE("  *  Running CUDA DeconvolutionDepthWise forward  dynamic=1 dilation=%dx%d stride=%dx%d group=%d activation=%d",
                  dilation_w, dilation_h, stride_w, stride_h, group, activation_type);

        if (input_blobs.size() < 2 || (bias_term && input_blobs.size() < 3))
            return deconvolutiondepthwise_cuda_error(-100, "missing dynamic weights or bias");

        const CudaMat& input = input_blobs[0];
        const CudaMat& weights = input_blobs[1];
        const CudaMat empty;
        const CudaMat& bias = bias_term ? input_blobs[2] : empty;
        if (!valid_input(input, opt))
            return deconvolutiondepthwise_cuda_error(-100, "empty input or unsupported dimensions or storage");
        const int inch = input.dims == 3 ? input.c : 1;
        if (weights.empty() || !weights.gpu_data || weights.dims != 4 || weights.elemsize != input.elemsize
            || group <= 0 || inch % group != 0 || weights.c != inch || weights.d > INT_MAX / group || weights.w > INT_MAX / weights.h)
            return deconvolutiondepthwise_cuda_error(-100, "invalid dynamic weight dimensions or storage");
        if (bias_term && (bias.empty() || !bias.gpu_data || bias.elemsize != input.elemsize
                          || (size_t)bias.w * bias.h * bias.d * bias.c != (size_t)weights.d * group))
            return deconvolutiondepthwise_cuda_error(-100, "invalid dynamic bias dimensions or storage");

        output_blobs.resize(1);
        return run(input, weights, bias, output_blobs[0], opt);
    }

} // namespace ncnn

#endif // NCNN_CUDA
