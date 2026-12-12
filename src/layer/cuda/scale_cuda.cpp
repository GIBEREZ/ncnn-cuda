// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "scale_cuda.h"

#if NCNN_CUDA

#include <cstdlib>

namespace ncnn {

    static bool scale_cuda_debug_enabled()
    {
        static const bool enabled = getenv("NCNN_CUDA_DEBUG") != 0;
        return enabled;
    }

    static bool scale_cuda_blob_valid(const CudaMat& blob)
    {
        if (blob.empty() || blob.gpu_data == 0 || blob.elemsize != sizeof(float))
            return false;
        if (blob.dims < 1 || blob.dims > 4)
            return false;

        if (blob.dims == 1)
            return blob.cstep >= (size_t)blob.w;
        if (blob.dims == 2)
            return blob.cstep >= (size_t)blob.w * blob.h;

        return blob.cstep >= (size_t)blob.w * blob.h * blob.d;
    }

    static int scale_cuda_required_scale_count(const CudaMat& blob)
    {
        if (blob.dims == 1)
            return blob.w;
        if (blob.dims == 2)
            return blob.h;
        if (blob.dims == 3 || blob.dims == 4)
            return blob.c;

        return 0;
    }

    Scale_cuda::Scale_cuda()
    {
        support_cuda = true;
    }

    int Scale_cuda::load_model(const ModelBin& mb)
    {
        int ret = Scale::load_model(mb);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Scale load_model failed to load scale or bias data");
            return ret;
        }

        if (scale_data_size == -233)
            return 0;

        scale_data_gpu = CudaMat(scale_data);
        if (scale_data_gpu.empty() || scale_data_gpu.gpu_data == 0)
        {
            NCNN_LOGE("  *  CUDA Scale load_model failed to upload scale_data");
            return -100;
        }

        if (bias_term)
        {
            bias_data_gpu = CudaMat(bias_data);
            if (bias_data_gpu.empty() || bias_data_gpu.gpu_data == 0)
            {
                NCNN_LOGE("  *  CUDA Scale load_model failed to upload bias_data");
                return -100;
            }
        }

        return 0;
    }

    int Scale_cuda::forward_inplace(CudaMat& input_blob, const Option& /*opt*/) const
    {
        const bool debug = scale_cuda_debug_enabled();
        if (debug)
            NCNN_LOGE("  *  Running CUDA Scale inplace  scale_data_size=%d bias_term=%d source=model", scale_data_size, bias_term);

        if (scale_data_size == -233)
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  dynamic scale input was not supplied");
            return -100;
        }
        if (!scale_cuda_blob_valid(input_blob))
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  input_blob must be non-empty FP32");
            return -100;
        }

        const int required_scale_count = scale_cuda_required_scale_count(input_blob);
        if (scale_data_gpu.empty() || scale_data_gpu.gpu_data == 0
            || scale_data_gpu.elemsize != sizeof(float) || scale_data_gpu.total() < required_scale_count)
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  scale_data does not cover the input layout");
            return -100;
        }
        if (bias_term
            && (bias_data_gpu.empty() || bias_data_gpu.gpu_data == 0
                || bias_data_gpu.elemsize != sizeof(float) || bias_data_gpu.total() < required_scale_count))
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  bias_data does not cover the input layout");
            return -100;
        }

        const int ret = scale_cuda_inplace(input_blob, scale_data_gpu, bias_term ? bias_data_gpu : CudaMat());
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  kernel launch failed ret=%d", ret);
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  inplace output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
            NCNN_LOGE("  *  CUDA Scale inplace done");
        }

        return 0;
    }

    int Scale_cuda::forward_inplace(std::vector<CudaMat>& input_blobs, const Option& /*opt*/) const
    {
        const bool debug = scale_cuda_debug_enabled();
        if (debug)
            NCNN_LOGE("  *  Running CUDA Scale inplace  scale_data_size=%d bias_term=%d source=input_blob", scale_data_size, bias_term);

        if (input_blobs.size() != 2)
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  exactly two input blobs are required");
            return -100;
        }

        CudaMat& input_blob = input_blobs[0];
        const CudaMat& scale_blob = input_blobs[1];

        if (!scale_cuda_blob_valid(input_blob))
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  input_blob must be non-empty FP32");
            return -100;
        }
        if (scale_blob.empty() || scale_blob.gpu_data == 0 || scale_blob.elemsize != sizeof(float)
            || scale_blob.total() < scale_cuda_required_scale_count(input_blob))
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  scale input does not cover the input layout");
            return -100;
        }
        if (bias_term
            && (bias_data_gpu.empty() || bias_data_gpu.gpu_data == 0
                || bias_data_gpu.elemsize != sizeof(float)
                || bias_data_gpu.total() < scale_cuda_required_scale_count(input_blob)))
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  bias_data does not cover the input layout");
            return -100;
        }

        const int ret = scale_cuda_inplace(input_blob, scale_blob, bias_term ? bias_data_gpu : CudaMat());
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Scale inplace failed  kernel launch failed ret=%d", ret);
            return ret;
        }

        if (debug)
        {
            NCNN_LOGE("  *  inplace output_blob[0] w=%d,h=%d,d=%d,c=%d,dims=%d", input_blob.w, input_blob.h, input_blob.d, input_blob.c, input_blob.dims);
            NCNN_LOGE("  *  CUDA Scale inplace done");
        }

        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
