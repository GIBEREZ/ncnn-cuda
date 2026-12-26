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
        descale_data.release();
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
            descale_data = descales;
        }
        else
#endif // NCNN_INT8
            if (weight_data.elemsize != sizeof(float) && weight_data.elemsize != 2u)
                return -1;

        // A ModelBin view can end at the serialized array boundary.
        Mat weights = weight_data.dims == 1 ? weight_data : weight_data.reshape(weight_data_size);
        if (weights.empty() || weights.w != weight_data_size || weights.elempack != 1 || weights.n != 1)
            return -100;
        // External views may expire before upload_model. Copy only valid values.
        if (!weights.refcount)
        {
            Mat copy(weights.w, weights.elemsize);
            if (copy.empty())
                return -100;
            memcpy(copy.data, weights.data, (size_t)weights.w * weights.elemsize);
            weights = copy;
        }
        weight_data = weights;

        if (bias_term)
        {
            if (bias_data.elemsize != sizeof(float) || bias_data.elempack != 1 || bias_data.n != 1)
                return -1;

            Mat bias = bias_data.dims == 1 ? bias_data : bias_data.reshape(num_output);
            if (bias.empty() || bias.w != num_output)
                return -100;
            if (!bias.refcount)
            {
                Mat copy(num_output);
                if (copy.empty())
                    return -100;
                memcpy(copy.data, bias.data, (size_t)num_output * sizeof(float));
                bias = copy;
            }
            bias_data = bias;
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

    int ConvolutionDepthWise_cuda::upload_model(CudaTransfer& cmd, const Option& opt)
    {
        if (dynamic_weight)
            return 0;

        const Storage storage = int8_scale_term ? WeightFP32 : pipeline_storage(opt);
        if (weight_data.empty() || (weight_data.elemsize == 2u && (storage == WeightFP32 || (weight_storage != Unprepared && weight_storage != storage))))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise upload_model failed  missing or incompatible weight storage");
            return -1;
        }

        Mat weights = weight_data;
        if (storage != WeightFP32 && weight_data.elemsize == sizeof(float))
        {
            const int ret = convolutiondepthwise_prepare_weights16(weight_data, weights, storage == WeightBF16);
            if (ret != 0)
                return ret;
        }

        Option opt_upload = opt;
        opt_upload.use_fp16_storage = false;
        opt_upload.use_bf16_storage = false;
        cmd.record_upload(weights, weight_blob, opt_upload);
        if (weight_blob.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise upload_model failed  weights upload failed");
            return -100;
        }
        if (bias_term)
        {
            cmd.record_upload(bias_data, bias_blob, opt_upload);
            if (bias_blob.empty())
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise upload_model failed  bias_data upload failed");
                return -100;
            }
        }
        if (int8_scale_term)
        {
            cmd.record_upload(descale_data, descale_blob, opt_upload);
            if (descale_blob.empty())
            {
                NCNN_LOGE("  *  CUDA ConvolutionDepthWise upload_model failed  descale_data upload failed");
                return -100;
            }
        }
        weight_storage = storage;
        if (opt.lightmode)
        {
            weight_data.release();
            bias_data.release();
#if NCNN_INT8
            descale_data.release();
#endif
        }
        return 0;
    }

    static int finish_convolutiondepthwise(int ret, const CudaMat& output_blob, bool multi_input)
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
        if (multi_input)
            NCNN_LOGE("  *  forward output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        else
            NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward done");
        return 0;
    }

    int ConvolutionDepthWise_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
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

        if (input_blob.elemsize == 2u && weight_blob.elemsize == 2u && opt.use_bf16_storage != (weight_storage == WeightBF16))
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  mismatched 16-bit input and filter types");
            return -1;
        }
        const int ret = convolutiondepthwise_cuda(*this, input_blob, weight_blob, bias_blob, descale_blob, output_blob, weight_storage == WeightBF16, cmd, opt);
        return finish_convolutiondepthwise(ret, output_blob, false);
    }

    int ConvolutionDepthWise_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        if (input_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA ConvolutionDepthWise forward failed  missing input");
            return -100;
        }

        if (!dynamic_weight)
        {
            output_blobs.resize(1);
            return forward(input_blobs[0], output_blobs[0], cmd, opt);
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
                                                  bias_term ? input_blobs[2] : empty_bias, empty_bias, output_blobs[0], opt.use_bf16_storage, cmd, opt);
        return finish_convolutiondepthwise(ret, output_blobs[0], true);
    }

} // namespace ncnn

#endif // NCNN_CUDA
