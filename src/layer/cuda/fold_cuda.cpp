// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "fold_cuda.h"

#if NCNN_CUDA
#include <limits.h>

namespace ncnn {

    static int column_count(int length, int before, int after, int kernel, int dilation, int stride)
    {
        const long long padded = (long long)length + before + after;
        const long long span = ((long long)kernel - 1) * dilation + 1;
        if (length <= 0 || before < 0 || after < 0 || kernel <= 0 || dilation <= 0 || stride <= 0
            || padded < span || padded > INT_MAX)
            return 0;

        return (int)((padded - span) / stride + 1);
    }

    Fold_cuda::Fold_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Fold_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Fold forward  kernel=%dx%d dilation=%dx%d stride=%dx%d pad=%d,%d,%d,%d output=%dx%d",
                  kernel_w, kernel_h, dilation_w, dilation_h, stride_w, stride_h, pad_left, pad_right, pad_top, pad_bottom, output_w, output_h);
        if (input_blob.empty() || !input_blob.gpu_data || input_blob.dims != 2 || &input_blob == &output_blob)
        {
            NCNN_LOGE("  *  CUDA Fold forward failed  expected a nonempty column matrix and separate output");
            return -1;
        }
        const size_t bytes = input_blob.elemsize;
        if (bytes != 4u && (bytes != 2u || (!opt.use_fp16_storage && !opt.use_bf16_storage)))
        {
            NCNN_LOGE("  *  CUDA Fold forward failed  expected FP32 or enabled FP16/BF16 storage");
            return -1;
        }

        const int columns_w = column_count(output_w, pad_left, pad_right, kernel_w, dilation_w, stride_w);
        const int columns_h = column_count(output_h, pad_top, pad_bottom, kernel_h, dilation_h, stride_h);
        if (!columns_w || !columns_h || (long long)columns_w * columns_h != input_blob.w
            || kernel_w > input_blob.h / kernel_h || input_blob.h % (kernel_w * kernel_h))
        {
            NCNN_LOGE("  *  CUDA Fold forward failed  invalid geometry or incompatible column matrix %dx%d", input_blob.w, input_blob.h);
            return -1;
        }

        output_blob.create(output_w, output_h, input_blob.h / (kernel_w * kernel_h), bytes, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Fold forward failed  output allocation failed");
            return -100;
        }
        const int ret = fold_cuda(input_blob, output_blob, *this, columns_w, columns_h, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Fold forward failed  fold_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Fold forward done");
        return 0;
    }

} // namespace ncnn
#endif // NCNN_CUDA
