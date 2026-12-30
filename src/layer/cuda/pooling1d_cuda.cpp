// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "pooling1d_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    Pooling1D_cuda::Pooling1D_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Pooling1D_cuda::load_param(const ParamDict& pd)
    {
        const int ret = Pooling1D::load_param(pd);
#if NCNN_INT8
        support_int8_storage = ret == 0 && pooling_type == PoolMethod_MAX;
#endif
        return ret;
    }

    static bool pool_axis(int input, int kernel, int stride, int before, int after, int mode,
                          int& origin, int& padded, int& size)
    {
        if (kernel <= 0 || stride <= 0 || mode < 0 || mode > 3)
            return false;
        int64_t extent = (int64_t)input + before + after;
        origin = before;
        if (mode >= 2)
        {
            const int64_t pad = (int64_t)kernel + (input - 1) / stride * stride - input;
            origin = pad <= 0 ? 0 : (int)(mode == 2 ? pad / 2 : pad - pad / 2);
            extent = input + (pad > 0 ? pad : 0);
        }
        else if (mode == 0)
        {
            const int tail = (int)((extent - kernel) % stride);
            if (tail)
                extent += stride - tail;
        }
        if (extent > INT_MAX || extent < kernel || origin < 0)
            return false;
        padded = (int)extent;
        size = (padded - kernel) / stride + 1;
        return true;
    }

    int Pooling1D_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Pooling1D forward  type=%d kernel=%d stride=%d mode=%d include_pad=%d global=%d adaptive=%d",
                  pooling_type, kernel_w, stride_w, pad_mode, avgpool_count_include_pad, global_pooling, adaptive_pooling);
        const bool bytes = input_blob.elemsize == 1u && support_int8_storage && opt.use_int8_storage;
        const bool narrow = input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
        if (&input_blob == &output_blob || input_blob.empty() || (input_blob.dims != 1 && input_blob.dims != 2)
            || (input_blob.elemsize != 4u && !narrow && !bytes))
        {
            NCNN_LOGE("  *  CUDA Pooling1D forward failed  empty input, invalid shape, alias or storage");
            return -1;
        }
        if (pooling_type != PoolMethod_MAX && pooling_type != PoolMethod_AVE)
        {
            NCNN_LOGE("  *  CUDA Pooling1D forward failed  unsupported pooling method");
            return -1;
        }

        Pooling1DCudaWindow window = {};
        int outw = out_w;
        if (!global_pooling && !adaptive_pooling)
        {
            if (!pool_axis(input_blob.w, kernel_w, stride_w, pad_left, pad_right, pad_mode, window.left, window.padded_w, outw))
            {
                NCNN_LOGE("  *  CUDA Pooling1D forward failed  invalid kernel, stride or padding");
                return -1;
            }
        }

        if (global_pooling)
            output_blob.create(input_blob.h, input_blob.elemsize, opt.blob_cudaallocator);
        else
            output_blob.create(outw, input_blob.h, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA Pooling1D forward failed  output allocation failed");
            return -100;
        }

        const int ret = pooling1d_cuda(*this, input_blob, window, output_blob, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Pooling1D forward failed  pooling1d_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Pooling1D forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
