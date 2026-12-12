// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "deconvolution_cuda.h"

#if NCNN_CUDA

#ifndef NDEBUG
#define DECONVOLUTION_DEBUG(...) NCNN_LOGE(__VA_ARGS__)
#else
#define DECONVOLUTION_DEBUG(...) ((void)0)
#endif

namespace ncnn {

    Deconvolution_cuda::Deconvolution_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_packing = false;
        cublas_handle = 0;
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
        int ret = Deconvolution::load_param(pd);
        if (ret != 0)
            return ret;

        support_cuda = true;
        support_packing = false;
        return 0;
    }

    int Deconvolution_cuda::load_model(const ModelBin& mb)
    {
        if (dynamic_weight)
            return 0;

        int ret = Deconvolution::load_model(mb);
        if (ret != 0)
            return ret;

        if (weight_data.elemsize != sizeof(float) || (bias_term && bias_data.elemsize != sizeof(float)))
            return -1;

        const int maxk = kernel_w * kernel_h;
        const int inch = weight_data_size / num_output / maxk;

        // cuBLAS consumes the column-major view of [maxk * num_output, inch].
        Mat weight_data_transposed(maxk * num_output * inch);
        if (weight_data_transposed.empty())
            return deconvolution_cuda_error(-100, "weight workspace allocation failed");

        const float* src = weight_data;
        float* dst = weight_data_transposed;
        for (int oc = 0; oc < num_output; oc++)
        {
            for (int k = 0; k < maxk; k++)
            {
                float* dstptr = dst + ((size_t)oc * maxk + k) * inch;
                const float* srcptr = src + (size_t)oc * inch * maxk + k;
                for (int q = 0; q < inch; q++)
                {
                    dstptr[q] = srcptr[(size_t)q * maxk];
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
            return deconvolution_cuda_error(-100, "weight upload failed");

        if (bias_term)
        {
            bias_blob = CudaMat(bias_data);
            if (bias_blob.empty())
                return deconvolution_cuda_error(-100, "bias upload failed");
        }

        cublas_handle = deconvolution_cuda_create_cublas_handle();
        if (!cublas_handle)
            return deconvolution_cuda_error(-1, "cuBLAS handle unavailable");

        return 0;
    }

    int Deconvolution_cuda::upload_model(const Option& opt)
    {
        (void)opt;
        return 0;
    }

    int Deconvolution_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        DECONVOLUTION_DEBUG("  *  Running CUDA Deconvolution forward  kernel=%dx%d stride=%dx%d bias=%d activation=%d",
                            kernel_w, kernel_h, stride_w, stride_h, bias_term, activation_type);
        if (dynamic_weight)
            return deconvolution_cuda_error(-1, "dynamic model requires the vector input overload");
        const bool low_precision = input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage);
        if (input_blob.empty() || (!low_precision && input_blob.elemsize != sizeof(float)))
            return deconvolution_cuda_error(-100, "empty input or unsupported storage");
        if (weight_blob.empty() || (bias_term && bias_blob.empty()) || !cublas_handle)
            return deconvolution_cuda_error(-100, "weights, bias or cuBLAS handle unavailable");

        const int inch = input_blob.dims == 3 ? input_blob.c : 1;
        if (input_blob.dims != 2 && input_blob.dims != 3)
            return deconvolution_cuda_error(-100, "unsupported input dimensions");
        if ((size_t)weight_data_size != (size_t)inch * num_output * kernel_w * kernel_h)
            return deconvolution_cuda_error(-100, "weights do not match the input channels");

        if (low_precision)
        {
            const int ret = prepare_model16(opt.use_bf16_storage);
            if (ret != 0)
                return ret;
        }
        const int slot = opt.use_bf16_storage ? 1 : 0;
        const CudaMat& weights = low_precision ? weight16[slot] : weight_blob;
        const CudaMat& bias = low_precision ? bias16[slot] : bias_blob;

        const int ret = deconvolution_cuda(input_blob, weights, bias, inch, output_blob, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Deconvolution forward failed  ret=%d", ret);
            return ret;
        }
        DECONVOLUTION_DEBUG("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                            output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        DECONVOLUTION_DEBUG("  *  CUDA Deconvolution forward done");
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

        DECONVOLUTION_DEBUG("  *  Running CUDA Deconvolution forward  dynamic=1 stride=%dx%d bias=%d activation=%d",
                            stride_w, stride_h, bias_term, activation_type);
        const int ret = deconvolution_cuda_dynamic(input_blobs, output_blobs, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Deconvolution forward failed  ret=%d", ret);
            return ret;
        }
        DECONVOLUTION_DEBUG("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d",
                            output_blobs[0].w, output_blobs[0].h, output_blobs[0].d, output_blobs[0].c, output_blobs[0].dims);
        DECONVOLUTION_DEBUG("  *  CUDA Deconvolution forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
