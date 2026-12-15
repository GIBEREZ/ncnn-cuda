// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution_cuda.h"

#if NCNN_CUDA

#include <climits>
#include <cmath>
#include <cstring>

namespace ncnn {

    Deconvolution_cuda::Deconvolution_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_packing = false;
        cublas_handle = 0;
        weight_storage = Unprepared;
    }

    Deconvolution_cuda::~Deconvolution_cuda()
    {
        if (cublas_handle)
        {
            deconvolution_cuda_destroy_cublas_handle(cublas_handle);
            cublas_handle = 0;
        }
    }

    int Deconvolution_cuda::load_param(const ParamDict& pd)
    {
        one_blob_only = true;
        int ret = Deconvolution::load_param(pd);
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
            return deconvolution_cuda_error(-1, "invalid pack1 model data");

        if (data.dims != 1)
            data = data.reshape(count);
        if (data.empty())
            return deconvolution_cuda_error(-100, "flattening model data failed");

        // ModelBin may return a short-lived, unpadded view. Only copy valid elements.
        if (!data.refcount)
        {
            Mat copy(count, data.elemsize);
            if (copy.empty())
                return deconvolution_cuda_error(-100, "model data allocation failed");
            memcpy(copy.data, data.data, (size_t)count * data.elemsize);
            data = copy;
        }
        return 0;
    }

    int Deconvolution_cuda::load_model(const ModelBin& mb)
    {
        weight_storage = Unprepared;
        weight_blob.release();
        bias_blob.release();
        weight_data.release();
        bias_data.release();
        if (dynamic_weight)
            return 0;

        if (kernel_w <= 0 || kernel_h <= 0 || kernel_w > INT_MAX / kernel_h || num_output <= 0
            || weight_data_size <= 0 || weight_data_size % num_output != 0
            || weight_data_size / num_output % (kernel_w * kernel_h) != 0)
            return deconvolution_cuda_error(-1, "invalid static weight dimensions");

        // The storage options are only available at create_pipeline or forward.
        int ret = Deconvolution::load_model(mb);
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

        if (!cublas_handle)
            cublas_handle = deconvolution_cuda_create_cublas_handle();
        if (!cublas_handle)
            return deconvolution_cuda_error(-1, "cuBLAS handle unavailable");

        return 0;
    }

    Deconvolution_cuda::Storage Deconvolution_cuda::pipeline_storage(const Option& opt)
    {
        if (opt.use_bf16_storage)
            return WeightBF16;
        // As in Gemm, default FP16 options do not request a pack1 FP16 model.
        if (opt.use_fp16_storage && !opt.use_packing_layout && !opt.use_fp16_packed)
            return WeightFP16;
        return WeightFP32;
    }

    static unsigned short fp16_weight(float value)
    {
        // Recover ModelBin's expanded FP16 subnormals in units of 2^-24.
        const float magnitude = fabsf(value);
        if (magnitude > 0.f && magnitude < 1.f / 16384.f)
            return (value < 0.f ? 0x8000u : 0u) | (unsigned short)(magnitude * 16777216.f + 0.5f);
        return float32_to_float16(value);
    }

    static int upload_model_data(const Mat& data, CudaMat& device, int maxk, int outch, bool narrow, bool bf16)
    {
        if (data.empty() || (!narrow && data.elemsize != 4u))
            return deconvolution_cuda_error(-1, "missing or incompatible model storage");

        // Transpose directly into the final precision for cuBLAS. Bias uses maxk=1.
        const int inch = data.w / outch / maxk;
        const bool convert = narrow && data.elemsize == 4u;
        Mat host;
        if (convert || (maxk > 1 && inch > 1))
        {
            host.create(data.w, narrow ? (size_t)2u : (size_t)4u);
            if (host.empty())
                return deconvolution_cuda_error(-100, "model staging allocation failed");

            for (int oc = 0; oc < outch; oc++)
            {
                const int base = oc * inch * maxk;
                for (int k = 0; k < maxk; k++)
                {
                    for (int q = 0; q < inch; q++)
                    {
                        const int src = base + q * maxk + k;
                        const int dst = base + k * inch + q;
                        if (convert)
                            ((unsigned short*)host.data)[dst] = bf16 ? float32_to_bfloat16(data[src]) : fp16_weight(data[src]);
                        else if (narrow)
                            ((unsigned short*)host.data)[dst] = ((const unsigned short*)data.data)[src];
                        else
                            host[dst] = data[src];
                    }
                }
            }
        }
        else
        {
            host = data;
        }
        host.cstep = host.w;
        device = CudaMat(host);
        if (device.empty() || !device.gpu_data)
            return deconvolution_cuda_error(-100, "model upload failed");
        return 0;
    }

    int Deconvolution_cuda::prepare_model(Storage storage) const
    {
        if (weight_storage == storage)
            return 0;
        if (weight_storage != Unprepared && (weight_data.empty() || weight_data.elemsize == 2u || bias_data.elemsize == 2u))
            return deconvolution_cuda_error(-1, "reload the model to change its weight storage");

        CudaMat weights;
        CudaMat bias;
        int ret = upload_model_data(weight_data, weights, kernel_w * kernel_h, num_output, storage != WeightFP32, storage == WeightBF16);
        if (ret == 0 && bias_term)
            ret = upload_model_data(bias_data, bias, 1, num_output, storage != WeightFP32, storage == WeightBF16);
        if (ret != 0)
            return ret;

        weight_blob = weights;
        bias_blob = bias;
        weight_storage = storage;
        return 0;
    }

    int Deconvolution_cuda::create_pipeline(const Option& opt)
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

    int Deconvolution_cuda::upload_model(const Option& opt)
    {
        return create_pipeline(opt);
    }

    int Deconvolution_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Deconvolution forward  kernel=%dx%d stride=%dx%d bias=%d activation=%d",
                  kernel_w, kernel_h, stride_w, stride_h, bias_term, activation_type);
        if (dynamic_weight)
            return deconvolution_cuda_error(-1, "dynamic model requires the vector input overload");
        const bool low_precision = input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        if (input_blob.empty() || (!low_precision && input_blob.elemsize != sizeof(float)))
            return deconvolution_cuda_error(-100, "empty input or unsupported storage");
        if (!cublas_handle)
            return deconvolution_cuda_error(-100, "cuBLAS handle unavailable");

        const int inch = input_blob.dims == 3 ? input_blob.c : 1;
        if (input_blob.dims != 2 && input_blob.dims != 3)
            return deconvolution_cuda_error(-100, "unsupported input dimensions");
        if ((size_t)weight_data_size != (size_t)inch * num_output * kernel_w * kernel_h)
            return deconvolution_cuda_error(-100, "weights do not match the input channels");

        // Direct layer calls may omit create_pipeline and change precision.
        // Hold a snapshot so another caller cannot replace our model in flight.
        CudaMat direct_weights;
        CudaMat direct_bias;
        const bool direct = !weight_data.empty();
        Storage storage;
        if (direct)
        {
            std::lock_guard<std::mutex> lock(weight_mutex);
            storage = pipeline_storage(opt);
            const int ret = prepare_model(storage);
            if (ret != 0)
                return ret;
            direct_weights = weight_blob;
            direct_bias = bias_blob;
        }
        else
        {
            storage = weight_storage;
        }

        const CudaMat& weights = direct ? direct_weights : weight_blob;
        const CudaMat& bias = direct ? direct_bias : bias_blob;
        if (storage == Unprepared || weights.empty() || (bias_term && bias.empty()))
            return deconvolution_cuda_error(-100, "weights or bias unavailable");
        if (low_precision && storage != WeightFP32 && opt.use_bf16_storage != (storage == WeightBF16))
            return deconvolution_cuda_error(-1, "incompatible pipeline and input storage");

        // A masked layer can receive global options at forward.
        Option execution = opt;
        if (storage != WeightFP32)
        {
            execution.use_bf16_storage = storage == WeightBF16;
            execution.use_fp16_storage = storage == WeightFP16;
        }
        const int ret = deconvolution_cuda(input_blob, weights, bias, inch, output_blob, execution);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Deconvolution forward failed  deconvolution_cuda returned %d", ret);
            return ret;
        }
        if (output_blob.empty())
            return deconvolution_cuda_error(-100, "missing output");
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Deconvolution forward done");
        return 0;
    }

    int Deconvolution_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
        if (!dynamic_weight)
        {
            if (input_blobs.empty())
                return deconvolution_cuda_error(-100, "missing input");

            output_blobs.resize(1);
            return forward(input_blobs[0], output_blobs[0], opt);
        }

        NCNN_LOGE("  *  Running CUDA Deconvolution forward  dynamic=1 stride=%dx%d bias=%d activation=%d",
                  stride_w, stride_h, bias_term, activation_type);
        const int ret = deconvolution_cuda_dynamic(input_blobs, output_blobs, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Deconvolution forward failed  deconvolution_cuda_dynamic returned %d", ret);
            return ret;
        }
        if (output_blobs.empty() || output_blobs[0].empty())
            return deconvolution_cuda_error(-100, "missing output");
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                  output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        NCNN_LOGE("  *  CUDA Deconvolution forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
