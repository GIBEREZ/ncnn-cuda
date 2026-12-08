// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "permute_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_PERMUTE_CUDA_DEBUG
#define NCNN_PERMUTE_CUDA_DEBUG 0
#endif

namespace ncnn {

    static const int axis_permutations_2d[2][2] = {
        {0, 1},
        {1, 0}
    };

    static const int axis_permutations_3d[6][3] = {
        {0, 1, 2},
        {1, 0, 2},
        {0, 2, 1},
        {2, 0, 1},
        {1, 2, 0},
        {2, 1, 0}
    };

    static const int axis_permutations_4d[24][4] = {
        {0, 1, 2, 3},
        {1, 0, 2, 3},
        {0, 2, 1, 3},
        {2, 0, 1, 3},
        {1, 2, 0, 3},
        {2, 1, 0, 3},
        {0, 1, 3, 2},
        {1, 0, 3, 2},
        {0, 3, 1, 2},
        {3, 0, 1, 2},
        {1, 3, 0, 2},
        {3, 1, 0, 2},
        {0, 2, 3, 1},
        {2, 0, 3, 1},
        {0, 3, 2, 1},
        {3, 0, 2, 1},
        {2, 3, 0, 1},
        {3, 2, 0, 1},
        {1, 2, 3, 0},
        {2, 1, 3, 0},
        {1, 3, 2, 0},
        {3, 1, 2, 0},
        {2, 3, 1, 0},
        {3, 2, 1, 0}
    };

    Permute_cuda::Permute_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
    }

    int Permute_cuda::forward(const CudaMat& bottom_blob, CudaMat& top_blob, const Option& opt) const
    {
#if NCNN_PERMUTE_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Permute forward  order_type=%d", order_type);
#endif
        if (bottom_blob.empty() || !bottom_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Permute forward error: input is empty");
            return -100;
        }

        const int dims = bottom_blob.dims;
        if (dims == 1 || order_type == 0)
        {
            top_blob = bottom_blob;
        }
        else
        {
            if (dims < 2 || dims > 4 || order_type < 0 || order_type >= (dims == 2 ? 2 : dims == 3 ? 6 : 24))
            {
                NCNN_LOGE("  *  CUDA Permute forward error: invalid dims=%d order_type=%d", dims, order_type);
                return -1;
            }
            if (bottom_blob.elemsize != sizeof(float)
                    && !(bottom_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
            {
                NCNN_LOGE("  *  CUDA Permute forward error: unsupported input storage");
                return -1;
            }

            const int* axes = dims == 2 ? axis_permutations_2d[order_type]
                              : dims == 3 ? axis_permutations_3d[order_type] : axis_permutations_4d[order_type];
            const int shape[] = {bottom_blob.w, bottom_blob.h, dims == 3 ? bottom_blob.c : bottom_blob.d, bottom_blob.c};
            const int outw = shape[axes[0]];
            const int outh = shape[axes[1]];
            const int outd = dims == 4 ? shape[axes[2]] : 1;
            const int outc = dims >= 3 ? shape[axes[dims - 1]] : 1;
            const bool reuse_output = top_blob.dims == dims && top_blob.w == outw && top_blob.h == outh
                                      && top_blob.d == outd && top_blob.c == outc && top_blob.elemsize == bottom_blob.elemsize
                                      && top_blob.allocator == opt.blob_cudaallocator && top_blob.gpu_data
                                      && top_blob.gpu_data != bottom_blob.gpu_data;
            if (!reuse_output)
            {
                if (dims == 2)
                    top_blob.create(outw, outh, bottom_blob.elemsize, opt.blob_cudaallocator);
                else if (dims == 3)
                    top_blob.create(outw, outh, outc, bottom_blob.elemsize, opt.blob_cudaallocator);
                else
                    top_blob.create(outw, outh, outd, outc, bottom_blob.elemsize, opt.blob_cudaallocator);
            }
            if (top_blob.empty() || !top_blob.gpu_data)
            {
                NCNN_LOGE("  *  CUDA Permute forward error: output allocation failed");
                return -100;
            }

            const int ret = bottom_blob.elemsize == 2u ? permute_cuda_16bit(bottom_blob, top_blob, axes)
                                                       : permute_cuda(bottom_blob, top_blob, order_type);
            if (ret)
                return ret;
        }

#if NCNN_PERMUTE_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", top_blob.w, top_blob.h, top_blob.d, top_blob.c, top_blob.dims);
        NCNN_LOGE("  *  CUDA Permute forward done");
#endif
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
