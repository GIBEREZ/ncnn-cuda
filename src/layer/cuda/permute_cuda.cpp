// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "permute_cuda.h"

#if NCNN_CUDA

namespace ncnn {

    static const int axis_permutations_2d[2][2] = {
        {0, 1},
        {1, 0}};

    static const int axis_permutations_3d[6][3] = {
        {0, 1, 2},
        {1, 0, 2},
        {0, 2, 1},
        {2, 0, 1},
        {1, 2, 0},
        {2, 1, 0}};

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
        {3, 2, 1, 0}};

    Permute_cuda::Permute_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Permute_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Permute forward  order_type=%d", order_type);
        if (input_blob.empty() || !input_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Permute forward failed  input is empty");
            return -100;
        }

        const int dims = input_blob.dims;
        if (dims == 1 || order_type == 0)
        {
            output_blob = input_blob;
        }
        else
        {
            if (dims < 2 || dims > 4 || order_type < 0 || order_type >= (dims == 2 ? 2 : dims == 3 ? 6
                                                                                                   : 24))
            {
                NCNN_LOGE("  *  CUDA Permute forward failed  invalid dims=%d order_type=%d", dims, order_type);
                return -1;
            }
            if (input_blob.elemsize != sizeof(float) && input_blob.elemsize != 1u
                && !(input_blob.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage)))
            {
                NCNN_LOGE("  *  CUDA Permute forward failed  unsupported input storage");
                return -1;
            }

            // Swapping height and channels keeps row order when one of
            // them is a singleton. Both layouts must be free of padding.
            // Leave borrowed storage and independent destinations untouched.
            if (dims == 3 && order_type == 2 && (input_blob.h == 1 || input_blob.c == 1)
                && input_blob.cstep == (size_t)input_blob.w * input_blob.h
                && input_blob.w * input_blob.elemsize % 16 == 0 && input_blob.refcount
                && input_blob.alloc_bytes == input_blob.cstep * input_blob.c * input_blob.elemsize
                && (!output_blob.gpu_data || output_blob.gpu_data == input_blob.gpu_data))
            {
                const int channels = input_blob.h;
                output_blob = input_blob;
                output_blob.h = input_blob.c;
                output_blob.c = channels;
                output_blob.cstep = (size_t)output_blob.w * output_blob.h;

                NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
                NCNN_LOGE("  *  CUDA Permute forward done");
                return 0;
            }

            const int* axes = dims == 2   ? axis_permutations_2d[order_type]
                              : dims == 3 ? axis_permutations_3d[order_type]
                                          : axis_permutations_4d[order_type];
            const int shape[] = {input_blob.w, input_blob.h, dims == 3 ? input_blob.c : input_blob.d, input_blob.c};
            const int outw = shape[axes[0]];
            const int outh = shape[axes[1]];
            const int outd = dims == 4 ? shape[axes[2]] : 1;
            const int outc = dims >= 3 ? shape[axes[dims - 1]] : 1;
            const bool reuse_output = output_blob.dims == dims && output_blob.w == outw && output_blob.h == outh
                                      && output_blob.d == outd && output_blob.c == outc && output_blob.elemsize == input_blob.elemsize
                                      && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data
                                      && output_blob.gpu_data != input_blob.gpu_data;
            if (!reuse_output)
            {
                if (dims == 2)
                    output_blob.create(outw, outh, input_blob.elemsize, opt.blob_cudaallocator);
                else if (dims == 3)
                    output_blob.create(outw, outh, outc, input_blob.elemsize, opt.blob_cudaallocator);
                else
                    output_blob.create(outw, outh, outd, outc, input_blob.elemsize, opt.blob_cudaallocator);
            }
            if (output_blob.empty() || !output_blob.gpu_data)
            {
                NCNN_LOGE("  *  CUDA Permute forward failed  output allocation failed");
                return -100;
            }

            const int ret = permute_cuda(input_blob, output_blob, axes, cmd, opt);
            if (ret != 0)
            {
                NCNN_LOGE("  *  CUDA Permute forward failed  permute_cuda returned %d", ret);
                return ret;
            }
        }

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Permute forward done");
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
