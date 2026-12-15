// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "convolutiondepthwise_cuda.h"

#if NCNN_CUDA

#include <string.h>

namespace ncnn {

    ConvolutionDepthWise_cuda::ConvolutionDepthWise_cuda()
    {
        weight_storage = Unprepared;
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
        weight_blob.release();
        bias_blob.release();
        descale_blob.release();
        weight_storage = Unprepared;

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
            if (weight_data.elemsize != sizeof(float) && weight_data.elemsize != 2u)
                return -1;

        // A ModelBin view can end at the serialized array boundary.
        Mat weights = weight_data.dims == 1 ? weight_data : weight_data.reshape(weight_data_size);
        if (weights.empty() || weights.w != weight_data_size || weights.elempack != 1 || weights.n != 1)
            return -100;
        weights.cstep = weights.w;
        if (int8_scale_term)
        {
            weight_blob = CudaMat(weights);
            if (weight_blob.empty())
                return -100;
            weight_data.release();
        }
        else
        {
            // load_model has no precision options. Keep an owned vector until
            // create_pipeline, including for short-lived external model views.
            if (!weights.refcount)
            {
                Mat copy(weights.w, weights.elemsize);
                if (copy.empty())
                    return -100;
                memcpy(copy.data, weights.data, (size_t)weights.w * weights.elemsize);
                weights = copy;
            }
            weight_data = weights;
        }

        if (bias_term)
        {
            if (bias_data.elemsize != sizeof(float) || bias_data.elempack != 1 || bias_data.n != 1)
                return -1;

            Mat bias = bias_data.dims == 1 ? bias_data : bias_data.reshape(num_output);
            if (bias.empty() || bias.w != num_output)
                return -100;
            bias.cstep = bias.w;
            bias_blob = CudaMat(bias);
            if (bias_blob.empty())
                return -100;
            bias_data.release();
        }

        return 0;
    }

    ConvolutionDepthWise_cuda::Storage ConvolutionDepthWise_cuda::pipeline_storage(const Option& opt)
    {
        if (opt.use_bf16_storage)
            return WeightBF16;

        // FP16 options default to true. Only explicit pack1 selects FP16
        // filters at pipeline creation, as for Gemm_cuda.
        if (opt.use_fp16_storage && !opt.use_fp16_packed && !opt.use_packing_layout)
            return WeightFP16;
        return WeightFP32;
    }

    int ConvolutionDepthWise_cuda::prepare_weights(Storage storage) const
    {
        if (storage == weight_storage)
            return 0;
        if (weight_data.empty() || (weight_data.elemsize == 2u && (storage == WeightFP32 || weight_storage != Unprepared)))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  incompatible weight storage, reload the model");
            return -1;
        }

        CudaMat weights;
        if (storage != WeightFP32 && weight_data.elemsize == sizeof(float))
        {
            const int ret = convolutiondepthwise_prepare_weights16(weight_data, weights, storage == WeightBF16);
            if (ret != 0)
                return ret;
        }
        else
        {
            weights = CudaMat(weight_data);
            if (weights.empty())
                return -100;
        }

        weight_blob = weights;
        weight_storage = storage;
        return 0;
    }

    int ConvolutionDepthWise_cuda::create_pipeline(const Option& opt)
    {
        if (dynamic_weight || int8_scale_term)
            return 0;

        const int ret = prepare_weights(pipeline_storage(opt));
        if (ret != 0)
            return ret;
        weight_data.release();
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
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward done");
        return 0;
    }

    int ConvolutionDepthWise_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA ConvolutionDepthWise forward  kernel=%dx%d stride=%dx%d dilation=%dx%d group=%d bias=%d activation=%d dynamic=%d int8_scale_term=%d",
                  kernel_w, kernel_h, stride_w, stride_h, dilation_w, dilation_h, group, bias_term, activation_type, dynamic_weight, int8_scale_term);
        if (dynamic_weight || !support_cuda)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  invalid static dispatch");
            return -1;
        }

        if (input_blob.elemsize == 2u && !opt.use_fp16_storage && !opt.use_bf16_storage)
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  missing 16-bit input storage option");
            return -1;
        }

        // Direct calls may omit create_pipeline. Hold a snapshot so another
        // caller can change the cached format without replacing our weights.
        CudaMat direct_weights;
        const bool direct = !weight_data.empty() && !int8_scale_term;
        Storage storage;
        if (direct)
        {
            MutexLockGuard guard(weight_mutex);
            storage = pipeline_storage(opt);
            const int ret = prepare_weights(storage);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  prepare_weights returned %d", ret);
                return ret;
            }
            direct_weights = weight_blob;
        }
        else
        {
            storage = weight_storage;
        }

        const CudaMat& weights = direct ? direct_weights : weight_blob;
        Option execution = opt;
        if (storage == WeightFP16 || storage == WeightBF16)
        {
            if (input_blob.elemsize == 2u && opt.use_bf16_storage != (storage == WeightBF16))
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  mismatched 16-bit input and filter types");
                return -1;
            }
            // Net may pass the global options after creating a masked pipeline.
            execution.use_bf16_storage = storage == WeightBF16;
            execution.use_fp16_storage = storage == WeightFP16;
        }
        const int ret = convolutiondepthwise_cuda(*this, input_blob, weights, bias_blob, descale_blob, output_blob, execution);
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

        NCNN_LOGE("  *  Running CUDA ConvolutionDepthWise forward  kernel=%dx%d stride=%dx%d dilation=%dx%d group=%d bias=%d activation=%d dynamic=%d int8_scale_term=%d",
                  input_blobs[1].w, input_blobs[1].h, stride_w, stride_h, dilation_w, dilation_h, group, bias_term, activation_type, dynamic_weight, int8_scale_term);
        const CudaMat empty_bias;
        output_blobs.resize(1);
        const int ret = convolutiondepthwise_cuda(*this, input_blobs[0], input_blobs[1],
                                                  bias_term ? input_blobs[2] : empty_bias, empty_bias, output_blobs[0], opt);
        return finish_convolutiondepthwise(ret, output_blobs[0]);
    }

} // namespace ncnn

#endif // NCNN_CUDA
