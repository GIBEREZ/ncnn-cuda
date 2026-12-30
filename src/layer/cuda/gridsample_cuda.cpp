// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "gridsample_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    GridSample_cuda::GridSample_cuda()
    {
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int GridSample_cuda::load_param(const ParamDict& pd)
    {
        const int ret = GridSample::load_param(pd);
        support_int8_storage = ret == 0 && sample_type == Interpolation_NEAREST;
        return ret;
    }

    int GridSample_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA GridSample forward  sample_type=%d padding_mode=%d align_corner=%d permute_fusion=%d",
                  sample_type, padding_mode, align_corner, permute_fusion);
        if (input_blobs.size() != 2)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  expected image and grid, got %zu inputs", input_blobs.size());
            return -1;
        }

        const CudaMat& input_blob = input_blobs[0];
        const CudaMat& grid = input_blobs[1];
        if (input_blob.empty() || !input_blob.gpu_data || grid.empty() || !grid.gpu_data)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  image or sampling grid is empty");
            return -100;
        }
        const int dims = input_blob.dims;
        if ((dims != 3 && dims != 4) || grid.dims != dims || (permute_fusion ? grid.c : grid.w) != dims - 1)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  incompatible image dims=%d and grid dims=%d w=%d c=%d", dims, grid.dims, grid.w, grid.c);
            return -1;
        }
        if (dims == 4 && sample_type == Interpolation_BICUBIC)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  bicubic sampling requires a 2D image");
            return -1;
        }
        const bool narrow = input_blob.elemsize == 2u && (opt.use_fp16_storage || opt.use_bf16_storage);
        const bool bytes = input_blob.elemsize == 1u && opt.use_int8_storage && sample_type == Interpolation_NEAREST;
        if ((!narrow && !bytes && input_blob.elemsize != 4u) || (grid.elemsize != 4u && !(narrow && grid.elemsize == 2u)))
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  unsupported storage for image (%zu bytes) or grid (%zu bytes)", input_blob.elemsize, grid.elemsize);
            return -1;
        }

        // Interleaved grids are [2,W,H] or [3,W,H,D]. Planar grids put the coordinates last.
        const int outw = permute_fusion ? grid.w : grid.h;
        const int outh = permute_fusion ? grid.h : (dims == 3 ? grid.c : grid.d);
        const int outd = dims == 3 ? 1 : (permute_fusion ? grid.d : grid.c);
        CudaMat output_blob;
        if (dims == 3)
            output_blob.create(outw, outh, input_blob.c, input_blob.elemsize, opt.blob_cudaallocator);
        else
            output_blob.create(outw, outh, outd, input_blob.c, input_blob.elemsize, opt.blob_cudaallocator);
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  output allocation failed w=%d,h=%d,d=%d,c=%d", outw, outh, outd, input_blob.c);
            return -100;
        }

        const int ret = gridsample_cuda(input_blob, grid, output_blob, sample_type, padding_mode, align_corner, permute_fusion, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA GridSample forward failed  gridsample_cuda returned %d", ret);
            return ret;
        }

        output_blobs.resize(1);
        output_blobs[0] = output_blob;
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA GridSample forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
