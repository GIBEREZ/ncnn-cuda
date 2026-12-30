// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reshape_cuda.h"

#if NCNN_CUDA

#include <limits.h>

namespace ncnn {

    Reshape_cuda::Reshape_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
        support_int8_storage = true;
    }

    int Reshape_cuda::load_param(const ParamDict& pd)
    {
        return Reshape::load_param(pd);
    }

    static Mat cuda_mat_shape(const CudaMat& m)
    {
        if (m.dims == 1)
            return Mat(m.w, (void*)0, 4u);
        if (m.dims == 2)
            return Mat(m.w, m.h, (void*)0, 4u);
        if (m.dims == 3)
            return Mat(m.w, m.h, m.c, (void*)0, 4u);
        if (m.dims == 4)
            return Mat(m.w, m.h, m.d, m.c, (void*)0, 4u);

        return Mat();
    }

    int Reshape_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Reshape forward  w=%d h=%d d=%d c=%d expr=%s", w, h, d, c, shape_expr.c_str());
        const int ret = forward_impl(&input_blob, 1, output_blob, cmd, opt);
        if (ret != 0)
            return ret;

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Reshape forward done");
        return 0;
    }

    int Reshape_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, CudaCompute& cmd, const Option& opt) const
    {
        NCNN_LOGE("  *  Running CUDA Reshape forward  w=%d h=%d d=%d c=%d expr=%s", w, h, d, c, shape_expr.c_str());
        if (input_blobs.empty() || output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  missing input or output");
            return -1;
        }

        CudaMat& output_blob = output_blobs[0];
        const int ret = forward_impl(&input_blobs[0], input_blobs.size(), output_blob, cmd, opt);
        if (ret != 0)
            return ret;

        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output_blob.w, output_blob.h, output_blob.d, output_blob.c, output_blob.dims);
        NCNN_LOGE("  *  CUDA Reshape forward done");
        return 0;
    }

    int Reshape_cuda::forward_impl(const CudaMat* input_blobs, size_t input_count, CudaMat& output_blob, CudaCompute& cmd, const Option& opt) const
    {
        const CudaMat& input_blob = input_blobs[0];
        if (input_blob.empty() || !input_blob.gpu_data || !input_blob.elemsize)
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  empty input");
            return -100;
        }

        int rank = ndim;
        int outw = w;
        int outh = h;
        int outd = d;
        int outc = c;

        if (!shape_expr.empty()
#if NCNN_BATCH
            || support_batch
#endif
        )
        {
            std::vector<Mat> input_shapes(input_count);
            for (size_t i = 0; i < input_count; i++)
                input_shapes[i] = cuda_mat_shape(input_blobs[i]);

#if NCNN_BATCH
            if (support_batch)
            {
                Mat in_shape, out_shape;
                int in_axis, out_axis;
                size_t count;
                if (resolve_batch_shape(input_shapes, in_shape, out_shape, in_axis, out_axis, count) != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot resolve batch shape");
                    return -1;
                }
                if (out_shape.n != 1)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  CudaMat cannot represent output batch %d", out_shape.n);
                    return -1;
                }
                rank = out_shape.dims;
                outw = out_shape.w;
                outh = out_shape.h;
                outd = out_shape.d;
                outc = out_shape.c;
            }
            else
#endif
                if (eval_shape_expr(input_shapes, outw, outh, outd, outc) != 0)
            {
                NCNN_LOGE("  *  CUDA Reshape forward failed  invalid shape expression");
                return -1;
            }
        }

        const size_t total = (size_t)input_blob.w * input_blob.h * input_blob.d * input_blob.c;

        if (rank == 1)
        {
            // The omitted height parameter is -233, but a vector tensor has height 1.
            outh = 1;
            if (outw == 0)
                outw = input_blob.w;
            if (outw == -1)
                outw = (int)total;
        }
        else if (rank == 2)
        {
            if (outw == 0)
                outw = input_blob.w;
            if (outh == 0)
                outh = input_blob.h;

            if (outw == -1)
            {
                if (outh <= 0 || total % outh != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outw = (int)(total / outh);
            }
            if (outh == -1)
            {
                if (outw <= 0 || total % outw != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outh = (int)(total / outw);
            }
        }
        else if (rank == 3)
        {
            if (outw == 0)
                outw = input_blob.w;
            if (outh == 0)
                outh = input_blob.h;
            if (outc == 0)
                outc = input_blob.c;

            if (outw == -1)
            {
                const size_t denom = (size_t)outh * outc;
                if (denom == 0 || total % denom != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outw = (int)(total / denom);
            }
            if (outh == -1)
            {
                const size_t denom = (size_t)outw * outc;
                if (denom == 0 || total % denom != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outh = (int)(total / denom);
            }
            if (outc == -1)
            {
                const size_t denom = (size_t)outw * outh;
                if (denom == 0 || total % denom != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outc = (int)(total / denom);
            }
        }
        else if (rank == 4)
        {
            if (outw == 0)
                outw = input_blob.w;
            if (outh == 0)
                outh = input_blob.h;
            if (outd == 0)
                outd = input_blob.d;
            if (outc == 0)
                outc = input_blob.c;

            if (outw == -1)
            {
                const size_t denom = (size_t)outh * outd * outc;
                if (denom == 0 || total % denom != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outw = (int)(total / denom);
            }
            if (outh == -1)
            {
                const size_t denom = (size_t)outw * outd * outc;
                if (denom == 0 || total % denom != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outh = (int)(total / denom);
            }
            if (outd == -1)
            {
                const size_t denom = (size_t)outw * outh * outc;
                if (denom == 0 || total % denom != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outd = (int)(total / denom);
            }
            if (outc == -1)
            {
                const size_t denom = (size_t)outw * outh * outd;
                if (denom == 0 || total % denom != 0)
                {
                    NCNN_LOGE("  *  CUDA Reshape forward failed  cannot infer output extent from element count");
                    return -1;
                }
                outc = (int)(total / denom);
            }
        }
        else
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  unsupported rank %d", rank);
            return -1;
        }

        size_t output_total = 0;
        if (rank == 1)
            output_total = outw;
        if (rank == 2)
            output_total = (size_t)outw * outh;
        if (rank == 3)
            output_total = (size_t)outw * outh * outc;
        if (rank == 4)
            output_total = (size_t)outw * outh * outd * outc;

        if (output_total != total)
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  output element count differs from input");
            return -1;
        }

        const int ret = reshape_cuda(input_blob, output_blob, rank, outw, outh, outd, outc, cmd, opt);
        if (ret != 0)
            return ret;
        if (output_blob.empty() || !output_blob.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  empty output");
            return -100;
        }

        return 0;
    }

    int Reshape_cuda::reshape_cuda(const CudaMat& input_blob, CudaMat& output_blob, int rank, int outw, int outh, int outd, int outc, CudaCompute& cmd, const Option& opt) const
    {
        const size_t elemsize = input_blob.elemsize;
        const size_t in_plane = (size_t)input_blob.w * input_blob.h * input_blob.d;
        const size_t in_cstep = input_blob.dims >= 3 ? input_blob.cstep : in_plane;
        if (rank < 4)
            outd = 1;
        if (rank < 3)
            outc = 1;
        if (outw <= 0 || outh <= 0 || outd <= 0 || outc <= 0)
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  nonpositive output extent");
            return -1;
        }

        const size_t out_plane = (size_t)outw * outh * outd;
        const size_t out_cstep = alignSize(out_plane * elemsize, 16) / elemsize;

        // Preserve the original aliasing cases, including reshaping within padded channels.
        const bool contiguous = in_cstep == in_plane && (rank < 3 || out_cstep == out_plane);
        const bool same_partition = in_plane == out_plane && in_cstep == out_cstep;
        if (contiguous || same_partition)
        {
            output_blob = input_blob;
            output_blob.dims = rank;
            output_blob.w = outw;
            output_blob.h = outh;
            output_blob.d = outd;
            output_blob.c = outc;
            output_blob.cstep = out_cstep;
            return 0;
        }

        // A prior result may still be referenced by another layer. Only reuse private storage.
        const bool reuse_output = output_blob.dims == rank && output_blob.w == outw && output_blob.h == outh
                                  && output_blob.d == outd && output_blob.c == outc && output_blob.elemsize == elemsize
                                  && output_blob.allocator == opt.blob_cudaallocator && output_blob.gpu_data
                                  && output_blob.gpu_data != input_blob.gpu_data
                                  && output_blob.refcount && NCNN_XADD(output_blob.refcount, 0) == 1
                                  && output_blob.cstep >= out_plane && output_blob.cstep <= (size_t)INT_MAX / outc
                                  && output_blob.alloc_bytes >= ((outc - 1) * output_blob.cstep + out_plane) * elemsize;

        CudaMat allocated;
        CudaMat& output = reuse_output ? output_blob : allocated;
        if (!reuse_output)
        {
            if (rank == 1)
                output.create(outw, elemsize, opt.blob_cudaallocator);
            else if (rank == 2)
                output.create(outw, outh, elemsize, opt.blob_cudaallocator);
            else if (rank == 3)
                output.create(outw, outh, outc, elemsize, opt.blob_cudaallocator);
            else
                output.create(outw, outh, outd, outc, elemsize, opt.blob_cudaallocator);
            if (output.empty() || !output.gpu_data)
            {
                NCNN_LOGE("  *  CUDA Reshape forward failed  output allocation failed");
                return -100;
            }
        }

        const int ret = ncnn::reshape_cuda(input_blob, output, cmd, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  reshape_cuda returned %d", ret);
            return ret;
        }
        if (!reuse_output)
            output_blob = output;
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
