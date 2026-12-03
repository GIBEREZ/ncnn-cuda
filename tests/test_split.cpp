// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA
#include <memory>
#endif

static int test_split(const ncnn::Mat& a, int top_blob_count)
{
    ncnn::ParamDict pd;

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(1);
    as[0] = a;

    int ret = test_layer("Split", pd, weights, as, top_blob_count);
    if (ret != 0)
    {
        fprintf(stderr, "test_split failed a.dims=%d a=(%d %d %d %d) top_blob_count=%d\n", a.dims, a.w, a.h, a.d, a.c, top_blob_count);
    }

    return ret;
}

#if NCNN_CUDA
static ncnn::Mat download_cuda_mat(const ncnn::CudaMat& src)
{
    ncnn::Mat dst;
    if (src.dims == 1)
        dst.create(src.w, src.elemsize);
    else if (src.dims == 2)
        dst.create(src.w, src.h, src.elemsize);
    else if (src.dims == 3)
        dst.create(src.w, src.h, src.c, src.elemsize);
    else if (src.dims == 4)
        dst.create(src.w, src.h, src.d, src.c, src.elemsize);

    ncnn::cudaMemcpy(dst.data, src.gpu_data, dst.total() * dst.elemsize, ncnn::cudaMemcpyDeviceToHost);
    return dst;
}

static int test_split_cuda_aliasing()
{
    ncnn::Mat a(5, 7, 3);
    a.fill(-0.25f);

    ncnn::CudaMat a_cuda(a);
    if (a_cuda.empty())
    {
        fprintf(stderr, "test_split_cuda_aliasing input upload failed\n");
        return -1;
    }

    const int top_blob_count = 3;
    std::vector<ncnn::CudaMat> bottom_blobs(1);
    std::vector<ncnn::CudaMat> top_blobs(top_blob_count);
    bottom_blobs[0] = a_cuda;

    ncnn::ParamDict pd;
    ncnn::Option opt;
    opt.use_cuda = true;

    std::unique_ptr<ncnn::Layer> split(ncnn::create_layer_cuda("Split"));
    if (!split || !split->support_cuda || split->load_param(pd) != 0)
    {
        fprintf(stderr, "test_split_cuda_aliasing create Split_cuda failed\n");
        return -1;
    }

    if (split->forward(bottom_blobs, top_blobs, opt) != 0)
    {
        fprintf(stderr, "test_split_cuda_aliasing forward failed\n");
        return -1;
    }

    for (int i = 0; i < top_blob_count; i++)
    {
        if (top_blobs[i].gpu_data != a_cuda.gpu_data || top_blobs[i].refcount != a_cuda.refcount
            || top_blobs[i].dims != a.dims || top_blobs[i].w != a.w || top_blobs[i].h != a.h
            || top_blobs[i].c != a.c)
        {
            fprintf(stderr, "test_split_cuda_aliasing output %d does not alias input\n", i);
            return -1;
        }
    }

    a_cuda.release();
    bottom_blobs[0].release();
    if (*top_blobs[0].refcount != top_blob_count)
    {
        fprintf(stderr, "test_split_cuda_aliasing unexpected refcount %d\n", *top_blobs[0].refcount);
        return -1;
    }

    ncnn::Mat out = download_cuda_mat(top_blobs[1]);
    for (int i = 0; i < out.total(); i++)
    {
        if (((const float*)out.data)[i] != -0.25f)
        {
            fprintf(stderr, "test_split_cuda_aliasing output lifetime failed at %d\n", i);
            return -1;
        }
    }

    std::unique_ptr<ncnn::Layer> relu(ncnn::create_layer_cuda("ReLU"));
    if (!relu || relu->load_param(pd) != 0 || relu->forward_inplace(top_blobs[0], opt) != 0
        || ncnn::cudaDeviceSynchronize() != ncnn::cudaSuccess)
    {
        fprintf(stderr, "test_split_cuda_aliasing downstream inplace failed\n");
        return -1;
    }

    out = download_cuda_mat(top_blobs[1]);
    for (int i = 0; i < out.total(); i++)
    {
        if (((const float*)out.data)[i] != 0.f)
        {
            fprintf(stderr, "test_split_cuda_aliasing downstream alias mismatch at %d\n", i);
            return -1;
        }
    }

    return 0;
}
#endif // NCNN_CUDA

static int test_split_4d()
{
    return 0
           || test_split(RandomMat(5, 7, 3, 16), 2)
           || test_split(RandomMat(3, 5, 4, 13), 3);
}

static int test_split_0()
{
    return 0
           || test_split(RandomMat(5, 7, 16), 2)
           || test_split(RandomMat(3, 5, 13), 3);
}

static int test_split_1()
{
    return 0
           || test_split(RandomMat(6, 16), 2)
           || test_split(RandomMat(7, 15), 3);
}

static int test_split_2()
{
    return 0
           || test_split(RandomMat(128), 2)
           || test_split(RandomMat(127), 3);
}

int main()
{
    SRAND(7767517);

    return 0
           || test_split_4d()
           || test_split_0()
           || test_split_1()
           || test_split_2()
#if NCNN_CUDA
           || test_split_cuda_aliasing()
#endif
        ;
}
