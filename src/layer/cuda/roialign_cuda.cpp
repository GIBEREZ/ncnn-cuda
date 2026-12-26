// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "roialign_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    ROIAlign_cuda::ROIAlign_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int ROIAlign_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA ROIAlign forward  pooled=%dx%d spatial_scale=%g sampling_ratio=%d aligned=%d version=%d",
                  pooled_width, pooled_height, spatial_scale, sampling_ratio, aligned, version);
        if (input_blobs.size() != 2 || &input_blobs == &output_blobs)
        {
            NCNN_LOGE("  *  CUDA ROIAlign forward failed  expected feature and ROI inputs and a separate output");
            return -1;
        }
        const CudaMat& input_blob = input_blobs[0];
        const CudaMat& roi = input_blobs[1];
        if (input_blob.empty() || !input_blob.gpu_data || roi.empty() || !roi.gpu_data)
        {
            NCNN_LOGE("  *  CUDA ROIAlign forward failed  empty feature or ROI input");
            return -100;
        }
        if ((size_t)roi.w * roi.h * roi.d < 4 || pooled_width <= 0 || pooled_height <= 0 || version < 0 || version > 1)
        {
            NCNN_LOGE("  *  CUDA ROIAlign forward failed  expected four contiguous coordinates, positive pooled dimensions and version 0 or 1");
            return -1;
        }

        const bool narrow = opt.use_fp16_storage || opt.use_bf16_storage;
        if ((input_blob.elemsize != 4u && !(narrow && input_blob.elemsize == 2u))
            || (roi.elemsize != 4u && !(narrow && roi.elemsize == 2u)))
        {
            NCNN_LOGE("  *  CUDA ROIAlign forward failed  unsupported feature or ROI storage");
            return -1;
        }

        output_blobs.resize(1);
        CudaMat& output_blob = output_blobs[0];
        if (output_blob.empty() || !output_blob.gpu_data || !output_blob.refcount || NCNN_XADD(output_blob.refcount, 0) != 1
            || output_blob.gpu_data == input_blob.gpu_data || output_blob.gpu_data == roi.gpu_data
            || output_blob.allocator != opt.blob_cudaallocator || output_blob.dims != 3
            || output_blob.w != pooled_width || output_blob.h != pooled_height || output_blob.c != input_blob.c
            || output_blob.elemsize != input_blob.elemsize)
        {
            output_blob.create(pooled_width, pooled_height, input_blob.c, input_blob.elemsize, opt.blob_cudaallocator);
            if (output_blob.empty() || !output_blob.gpu_data)
            {
                NCNN_LOGE("  *  CUDA ROIAlign forward failed  output allocation failed");
                return -100;
            }
        }

        const int ret = roialign_cuda(input_blob, roi, output_blob, spatial_scale, sampling_ratio, aligned, version, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA ROIAlign forward failed  roialign_cuda returned %d", ret);
            return ret;
        }
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA ROIAlign forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
