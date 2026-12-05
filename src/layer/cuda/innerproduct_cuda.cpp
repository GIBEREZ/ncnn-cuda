// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "innerproduct_cuda.h"

#if NCNN_CUDA

#include "innerproduct.h"

#ifndef NCNN_INNERPRODUCT_CUDA_DEBUG
#define NCNN_INNERPRODUCT_CUDA_DEBUG 0
#endif

namespace ncnn {
    InnerProduct_cuda::InnerProduct_cuda()
    {
        one_blob_only = true;
        support_cuda = true;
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
        activation_type = params.activation_type;
        activation_params = params.activation_params;
        return 0;
    }

    int InnerProduct_cuda::load_model(const ModelBin& mb)
    {
        weight_blob = CudaMat(mb.load(weight_data_size, 0));
        if (weight_blob.empty())
            return -100;

        if (bias_term)
        {
            bias_blob = CudaMat(mb.load(num_output, 1));
            if (bias_blob.empty())
                return -100;
        }
        else
            bias_blob.release();

        return 0;
    }

    int InnerProduct_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
#if NCNN_INNERPRODUCT_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA InnerProduct forward  num_output=%d bias=%d activation=%d", num_output, bias_term, activation_type);
#endif
        if (input_blob.empty() || weight_blob.empty() || (bias_term && bias_blob.empty()))
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  missing input, weights or bias");
            return -100;
        }
        if (input_blob.elemsize != 4u || weight_blob.elemsize != 4u || (bias_term && bias_blob.elemsize != 4u))
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  expected FP32 input and model");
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
        if (output_blob.empty() || output_blob.dims != (matrix ? 2 : 1) || output_blob.w != num_output
            || output_blob.h != rows || output_blob.elemsize != 4u || output_blob.allocator != opt.blob_cudaallocator)
        {
            if (matrix)
                output_blob.create(num_output, rows, (size_t)4u, opt.blob_cudaallocator);
            else
                output_blob.create(num_output, (size_t)4u, opt.blob_cudaallocator);
        }
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  output allocation failed");
            return -100;
        }

        const float param0 = activation_params.w > 0 ? activation_params[0] : 0.f;
        const float param1 = activation_params.w > 1 ? activation_params[1] : 0.f;
        const int err = innerproduct_cuda(input_blob, output_blob, weight_blob, bias_blob, num_input, activation_type, param0, param1);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("  *  CUDA InnerProduct forward failed  kernel launch: %s", cudaGetErrorString((cudaError_t)err));
            return -1;
        }

#if NCNN_INNERPRODUCT_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA InnerProduct forward done");
#endif
        return 0;
    }
} // namespace ncnn

#endif // NCNN_CUDA
