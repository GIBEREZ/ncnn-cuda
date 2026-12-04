// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA
#include <math.h>
#include "layer/cuda/erf_cuda.h"
#endif

static int test_erf(const ncnn::Mat& a, int flag = 0)
{
    ncnn::ParamDict pd;

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Erf", pd, weights, a, 0.001, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_erf failed a.dims=%d a=(%d %d %d %d)\n", a.dims, a.w, a.h, a.d, a.c);
    }

    return ret;
}

// cpu pack8/pack16 cases reuse the Vulkan pack4 path covered by the pack4 cases
// keep the 1d sizes for dispatch boundary coverage
static int test_erf_0()
{
    return 0
           || test_erf(RandomMat(5, 6, 7, 24), TEST_LAYER_DISABLE_GPU_TESTING)
           || test_erf(RandomMat(7, 8, 9, 12))
           || test_erf(RandomMat(3, 4, 5, 13))
           || test_erf(RandomMat(10, 12, 5))
           || test_erf(RandomMat(3, 6, 18))
           || test_erf(RandomMat(12, 4, 7));
}

static int test_erf_1()
{
    return 0
           || test_erf(RandomMat(12, 28))
           || test_erf(RandomMat(20, 15))
           || test_erf(RandomMat(19, 13));
}

static int test_erf_2()
{
    return 0
           || test_erf(RandomMat(64))
           || test_erf(RandomMat(156))
           || test_erf(RandomMat(243));
}

static ncnn::Mat erf_boundary_mat(int w)
{
    const float values[] = {-100.f, -6.f, -1.f, -0.f, 0.f, 1.f, 6.f, 100.f};
    ncnn::Mat a(w);
    for (int i = 0; i < w; i++)
        a[i] = values[i % 8];

    return a;
}

static int test_erf_3()
{
    return 0
           || test_erf(erf_boundary_mat(128))
           || test_erf(erf_boundary_mat(127))
           || test_erf(erf_boundary_mat(1));
}

#if NCNN_CUDA
static ncnn::Mat erf_cuda_download(const ncnn::CudaMat& cuda_mat)
{
    ncnn::Mat mat;
    if (cuda_mat.dims == 1)
        mat.create(cuda_mat.w, cuda_mat.elemsize);
    else if (cuda_mat.dims == 2)
        mat.create(cuda_mat.w, cuda_mat.h, cuda_mat.elemsize);
    else if (cuda_mat.dims == 3)
        mat.create(cuda_mat.w, cuda_mat.h, cuda_mat.c, cuda_mat.elemsize);
    else if (cuda_mat.dims == 4)
        mat.create(cuda_mat.w, cuda_mat.h, cuda_mat.d, cuda_mat.c, cuda_mat.elemsize);

    if (!mat.empty())
        ncnn::cudaMemcpy(mat.data, cuda_mat.gpu_data, mat.total() * mat.elemsize, ncnn::cudaMemcpyDeviceToHost);

    return mat;
}

static int test_erf_cuda_forward(const ncnn::Mat& a)
{
    ncnn::Option opt;
    opt.use_cuda = true;

    ncnn::Mat reference = a.clone();
    ncnn::Erf reference_layer;
    if (reference_layer.forward_inplace(reference, opt) != 0)
        return -1;

    ncnn::Erf_cuda cuda_layer;
    ncnn::CudaMat input(a);
    ncnn::CudaMat output;
    if (cuda_layer.forward(input, output, opt) != 0)
    {
        fprintf(stderr, "test_erf CUDA forward failed a=(%d %d %d %d)\n", a.w, a.h, a.d, a.c);
        return -1;
    }
    if (output.gpu_data == input.gpu_data)
    {
        fprintf(stderr, "test_erf CUDA forward unexpectedly reused input storage\n");
        return -1;
    }

    ncnn::Mat actual = erf_cuda_download(output);
    ncnn::Mat input_actual = erf_cuda_download(input);

    if (CompareMat(reference, actual, 0.001f) != 0)
    {
        fprintf(stderr, "test_erf CUDA forward mismatch a=(%d %d %d %d)\n", a.w, a.h, a.d, a.c);
        return -1;
    }
    if (CompareMat(a, input_actual, 0.f) != 0)
    {
        fprintf(stderr, "test_erf CUDA forward modified input a=(%d %d %d %d)\n", a.w, a.h, a.d, a.c);
        return -1;
    }

    float max_error = 0.f;
    const int reference_size = reference.w * reference.h * reference.d * reference.c;
    for (int i = 0; i < reference_size; i++)
        max_error = std::max(max_error, fabsf(reference[i] - actual[i]));
    printf("test_erf CUDA forward max_abs_error=%.9g a=(%d %d %d %d)\n", max_error, a.w, a.h, a.d, a.c);

    return 0;
}
#endif

int main()
{
    SRAND(7767517);

    return 0
           || test_erf_0()
           || test_erf_1()
           || test_erf_2()
           || test_erf_3()
#if NCNN_CUDA
           || test_erf_cuda_forward(erf_boundary_mat(128))
           || test_erf_cuda_forward(erf_boundary_mat(127))
           || test_erf_cuda_forward(erf_boundary_mat(1))
#endif
           ;
}
