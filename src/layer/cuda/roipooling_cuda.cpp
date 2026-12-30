// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "roipooling_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    ROIPooling_cuda::ROIPooling_cuda()
    {
        one_blob_only = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int ROIPooling_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA ROIPooling forward  pooled=%dx%d spatial_scale=%g", pooled_width, pooled_height, spatial_scale);
        if (input_blobs.size() != 2 || &input_blobs == &output_blobs)
        {
            NCNN_LOGE("  *  CUDA ROIPooling forward failed  expected a feature map, ROI and separate output");
            return -1;
        }
        const CudaMat& input_blob = input_blobs[0];
        const CudaMat& roi = input_blobs[1];
        if (input_blob.empty() || roi.empty())
        {
            NCNN_LOGE("  *  CUDA ROIPooling forward failed  empty feature map or ROI");
            return -100;
        }
        if ((size_t)roi.w * roi.h * roi.d < 4 || pooled_width <= 0 || pooled_height <= 0)
        {
            NCNN_LOGE("  *  CUDA ROIPooling forward failed  invalid ROI or pooled dimensions");
            return -1;
        }
        const bool narrow = opt.use_fp16_storage || opt.use_bf16_storage;
        if ((input_blob.elemsize != 4u && !(narrow && input_blob.elemsize == 2u))
            || (roi.elemsize != 4u && !(narrow && roi.elemsize == 2u)))
        {
            NCNN_LOGE("  *  CUDA ROIPooling forward failed  unsupported feature map or ROI storage");
            return -1;
        }

        output_blobs.resize(1);
        CudaMat& output_blob = output_blobs[0];
        output_blob.create(pooled_width, pooled_height, input_blob.c, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty())
        {
            NCNN_LOGE("  *  CUDA ROIPooling forward failed  output allocation failed");
            return -100;
        }
        const int ret = roipooling_cuda(input_blob, roi, output_blob, spatial_scale, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ROIPooling forward failed  roipooling_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ROIPooling forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
