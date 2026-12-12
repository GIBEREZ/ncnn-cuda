// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "innerproduct_cuda.h"

#if NCNN_CUDA

#include "innerproduct.h"

namespace ncnn {

    InnerProduct_cuda::InnerProduct_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int InnerProduct_cuda::load_param(const ParamDict& pd)
    {
        InnerProduct params;
        const int ret = params.load_param(pd);
        if (ret != 0)
            return ret;

        num_output = params.num_output;
        bias_term = params.bias_term;
        weight_data_size = params.weight_data_size;
#if NCNN_INT8
        int8_scale_term = params.int8_scale_term;
        support_int8_storage = params.support_int8_storage;
        support_fp16_storage = !int8_scale_term;
        support_bf16_storage = !int8_scale_term;
#endif
        activation_type = params.activation_type;
        activation_params = params.activation_params;
        return 0;
    }

    int InnerProduct_cuda::load_model(const ModelBin& mb)
    {
        Mat weights = mb.load(weight_data_size, 0);
        if (weights.empty())
            return -100;

        Mat bias;
        if (bias_term)
        {
            bias = mb.load(num_output, 1);
            if (bias.empty())
                return -100;
        }

#if NCNN_INT8
        CudaMat device_descales;
        float scale = 1.f;
        if (int8_scale_term)
        {
            const Mat scales = mb.load(num_output, 1);
            const Mat input_scales = mb.load(1, 1);
            if (scales.empty() || input_scales.empty() || scales.w != num_output || input_scales.w != 1
                || scales.elemsize != 4u || input_scales.elemsize != 4u)
                return -100;
            if (weights.elemsize == 4u)
            {
                // Match InnerProduct::load_model for models storing weights in FP32.
                const int num_input = weight_data_size / num_output;
                Option opt_q;
                opt_q.num_threads = 1;
                opt_q.use_packing_layout = false;
                Mat quantized;
                quantize_to_int8(weights.reshape(num_input, num_output), quantized, scales, opt_q);
                if (quantized.empty())
                    return -100;
                weights = quantized.reshape(weight_data_size);
            }
            if (weights.elemsize != 1u)
                return -1;

            scale = input_scales[0];
            Mat descales(num_output);
            if (descales.empty())
                return -100;
            for (int p = 0; p < num_output; p++)
                descales[p] = scales[p] == 0.f ? 0.f : 1.f / (scale * scales[p]);
            device_descales = CudaMat(descales);
            if (device_descales.empty())
                return -100;
        }
#endif
        // Serialized 1-D arrays are padded to four bytes, whereas CudaMat aligns to sixteen.
        // Limit the upload to the logical array even when the model reader returns a view.
        weights.cstep = weights.w;
        bias.cstep = bias.w;
        const CudaMat device_weights(weights);
        const CudaMat device_bias(bias);
        if (device_weights.empty() || (bias_term && device_bias.empty()))
            return -100;
        weight_blob = device_weights;
        bias_blob = device_bias;
#if NCNN_INT8
        descale_blob = device_descales;
        input_scale = scale;
#endif
        return 0;
    }

    int InnerProduct_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA InnerProduct forward  num_output=%d bias=%d activation=%d weight_bits=%d", num_output, bias_term, activation_type, (int)(weight_blob.elemsize * 8));
        if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  missing input, weights or bias");
            return -100;
        }
        const bool narrow = input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        bool valid_type = weight_blob.elemsize == 4u && (input_blob.elemsize == 4u || narrow);
#if NCNN_INT8
        const bool int8 = opt.use_int8_inference && weight_blob.elemsize == 1u && !descale_blob.empty();
        valid_type = valid_type || (int8 && (input_blob.elemsize == 4u || input_blob.elemsize == 1u));
#endif
        if (!valid_type || (bias_term && bias_blob.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  unsupported input/model precision");
            return -1;
        }
        if (num_output <= 0 || weight_data_size <= 0 || weight_data_size % num_output != 0)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  invalid weight dimensions");
            return -1;
        }

        const int num_input = weight_data_size / num_output;
        const bool matrix = input_blob.dims == 2 && input_blob.w == num_input;
        if (!matrix && (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.c != num_input)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  input size does not match weights");
            return -1;
        }
        const int rows = matrix ? input_blob.h : 1;
        const size_t output_elemsize = narrow ? 2u : 4u;
        if (output_blob.empty() || output_blob.dims != (matrix ? 2 : 1) || output_blob.w != num_output
            || output_blob.h != rows || output_blob.elemsize != output_elemsize || output_blob.allocator != opt.blob_cudaallocator)
        {
            if (matrix)
                output_blob.create(num_output, rows, output_elemsize, opt.blob_cudaallocator);
            else
                output_blob.create(num_output, output_elemsize, opt.blob_cudaallocator);
        }
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  output allocation failed");
            return -100;
        }

        const float param0 = activation_params.w > 0 ? activation_params[0] : 0.f;
        const float param1 = activation_params.w > 1 ? activation_params[1] : 0.f;
        int err;
#if NCNN_INT8
        if (int8)
        {
            const int spatial = input_blob.w * input_blob.h * input_blob.d;
            CudaMat packed = input_blob;
            if (input_blob.elemsize != 1u || (input_blob.c > 1 && input_blob.cstep != (size_t)spatial))
            {
                CudaAllocator* allocator = opt.workspace_cudaallocator;
                if (!allocator && opt.use_local_pool_allocator)
                {
                    int device;
                    if (cudaGetDevice(&device) == cudaSuccess)
                        allocator = CudaAllocator::get_device_pool(device);
                }
                packed.create(num_input * rows, (size_t)1u, allocator);
                if (packed.empty())
                {
                    NCNN_LOGE("  *  CUDA InnerProduct forward failed  quantized input allocation failed");
                    return -100;
                }
                err = innerproduct_cuda_pack_input(input_blob, packed, input_scale);
                if (err != cudaSuccess)
                {
                    NCNN_LOGE("  *  CUDA InnerProduct forward failed  input packing: %s", cudaGetErrorString((cudaError_t)err));
                    return -1;
                }
            }
            err = innerproduct_cuda_int8(packed, output_blob, weight_blob, bias_blob, descale_blob, num_input,
                                         opt.use_int8_arithmetic && opt.use_int8_storage, activation_type, param0, param1);
        }
        else
#endif
            err = innerproduct_cuda(input_blob, output_blob, weight_blob, bias_blob, num_input, activation_type, param0, param1, opt);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  kernel launch: %s", cudaGetErrorString((cudaError_t)err));
            return -1;
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA InnerProduct forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
