// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "reshape_cuda.h"

#if NCNN_CUDA

#ifndef NCNN_RESHAPE_CUDA_DEBUG
#define NCNN_RESHAPE_CUDA_DEBUG 0
#endif

namespace ncnn {

    Reshape_cuda::Reshape_cuda()
    {
        one_blob_only = true;
        support_inplace = false;
        support_cuda = true;
        support_fp16_storage = true;
        support_bf16_storage = true;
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

    int Reshape_cuda::forward(const CudaMat& input_blob, CudaMat& output_blob, const Option& opt) const
    {
        std::vector<CudaMat> input_blobs(1);
        input_blobs[0] = input_blob;
        std::vector<CudaMat> output_blobs(1);

        const int ret = forward(input_blobs, output_blobs, opt);
        output_blob = output_blobs[0];
        return ret;
    }

    int Reshape_cuda::forward(const std::vector<CudaMat>& input_blobs, std::vector<CudaMat>& output_blobs, const Option& opt) const
    {
#if NCNN_RESHAPE_CUDA_DEBUG
        NCNN_LOGE("  *  Running CUDA Reshape forward  w=%d h=%d d=%d c=%d expr=%s", w, h, d, c, shape_expr.c_str());
#endif
        if (input_blobs.empty() || output_blobs.empty())
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  missing input or output");
            return -1;
        }

        const CudaMat& input_blob = input_blobs[0];
        if (input_blob.empty() || !input_blob.gpu_data)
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
            std::vector<Mat> input_shapes(input_blobs.size());
            for (size_t i = 0; i < input_blobs.size(); i++)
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

        CudaMat& output = output_blobs[0];
        const int ret = reshape_cuda(input_blob, output, rank, outw, outh, outd, outc, opt);
        if (ret != 0)
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  %s", ret == -100 ? "output allocation failed" : "CUDA kernel launch failed");
            return ret;
        }
        if (output.empty() || !output.gpu_data)
        {
            NCNN_LOGE("  *  CUDA Reshape forward failed  empty output");
            return -100;
        }
#if NCNN_RESHAPE_CUDA_DEBUG
        NCNN_LOGE("  *  forward output_blob w=%d,h=%d,d=%d,c=%d,dims=%d", output.w, output.h, output.d, output.c, output.dims);
        NCNN_LOGE("  *  CUDA Reshape forward done");
#endif
        return 0;
    }

} // namespace ncnn

#endif // NCNN_CUDA
