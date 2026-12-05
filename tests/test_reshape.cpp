// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#include "layer_type.h"

#if NCNN_CUDA
#include <cuda_runtime_api.h>

#include <memory>
#endif

static int test_reshape(const ncnn::Mat& a, int outw, int outh, int outd, int outc)
{
    ncnn::ParamDict pd;
    pd.set(0, outw);  // w
    pd.set(1, outh);  // h
    pd.set(11, outd); // d
    pd.set(2, outc);  // c

    std::vector<ncnn::Mat> weights(0);

    int ret = test_layer("Reshape", pd, weights, a);
    if (ret != 0)
    {
        fprintf(stderr, "test_reshape failed a.dims=%d a=(%d %d %d %d) outw=%d outh=%d outd=%d outc=%d\n", a.dims, a.w, a.h, a.d, a.c, outw, outh, outd, outc);
    }

    return ret;
}

static int test_reshape_0()
{
    ncnn::Mat a = RandomMat(3, 8, 5, 32);

    return 0
           || test_reshape(a, 5, 8, 3, 32)
           || test_reshape(a, 3, 8, 32, 5)
           || test_reshape(a, 32, 5, 8, 3)
           || test_reshape(a, 4, 3, 16, -1)
           || test_reshape(a, 6, 16, -1, 2)
           || test_reshape(a, 4, -1, 8, 8)
           || test_reshape(a, -1, 16, 6, 2)
           || test_reshape(a, 16, 6, -233, -1)
           || test_reshape(a, 8, -1, -233, 8)
           || test_reshape(a, -1, 6, -233, 16)
           || test_reshape(a, 8, -1, -233, -233)
           || test_reshape(a, -1, 6, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_1()
{
    ncnn::Mat a = RandomMat(4, 5, 12, 26);

    return 0
           || test_reshape(a, 12, 5, 4, 26)
           || test_reshape(a, 4, 26, 12, 5)
           || test_reshape(a, 13, 5, 12, 8)
           || test_reshape(a, 2, 10, 8, -1)
           || test_reshape(a, 13, 4, -1, 10)
           || test_reshape(a, 13, -1, 12, 4)
           || test_reshape(a, -1, 26, 3, 16)
           || test_reshape(a, 13, 4, -233, -1)
           || test_reshape(a, 26, -1, -233, 12)
           || test_reshape(a, -1, 13, -233, 16)
           || test_reshape(a, 12, -1, -233, -233)
           || test_reshape(a, -1, 24, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_2()
{
    ncnn::Mat a = RandomMat(6, 7, 32);

    return 0
           || test_reshape(a, 6, 8, 4, 7)
           || test_reshape(a, 2, 6, 7, 16)
           || test_reshape(a, 7, 6, -233, 32)
           || test_reshape(a, 6, 32, -233, 7)
           || test_reshape(a, 32, 7, -233, 6)
           || test_reshape(a, 2, 6, -233, -1)
           || test_reshape(a, -1, 8, -233, 2)
           || test_reshape(a, -1, 4, -233, -233)
           || test_reshape(a, 8, -1, -233, -233)
           || test_reshape(a, 32, 42, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_3()
{
    ncnn::Mat a = RandomMat(4, 14, 26);

    return 0
           || test_reshape(a, 13, 4, 2, 14)
           || test_reshape(a, 1, 13, 7, 16)
           || test_reshape(a, 14, 8, -233, 13)
           || test_reshape(a, 4, 13, -233, 28)
           || test_reshape(a, 13, 14, -233, 8)
           || test_reshape(a, 2, 7, -233, -1)
           || test_reshape(a, -1, 13, -233, 2)
           || test_reshape(a, -1, 4, -233, -233)
           || test_reshape(a, 8, -1, -233, -233)
           || test_reshape(a, 16, 91, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_4()
{
    ncnn::Mat a = RandomMat(14, 32);

    return 0
           || test_reshape(a, 2, 7, 2, 16)
           || test_reshape(a, 16, 1, 7, 4)
           || test_reshape(a, 7, 2, -233, 32)
           || test_reshape(a, 4, 16, -233, 7)
           || test_reshape(a, 16, 14, -233, 2)
           || test_reshape(a, 2, 4, -233, -1)
           || test_reshape(a, -1, 8, -233, 2)
           || test_reshape(a, 28, 16, -233, -233)
           || test_reshape(a, -1, 14, -233, -233)
           || test_reshape(a, 16, -1, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_5()
{
    ncnn::Mat a = RandomMat(12, 28);

    return 0
           || test_reshape(a, 4, 3, 2, 14)
           || test_reshape(a, 1, 3, 14, 8)
           || test_reshape(a, 7, 2, -233, 24)
           || test_reshape(a, 2, 24, -233, 7)
           || test_reshape(a, 12, 14, -233, 2)
           || test_reshape(a, 2, 4, -233, -1)
           || test_reshape(a, -1, 4, -233, 2)
           || test_reshape(a, 21, 16, -233, -233)
           || test_reshape(a, -1, 14, -233, -233)
           || test_reshape(a, 3, -1, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_6()
{
    ncnn::Mat a = RandomMat(240);

    return 0
           || test_reshape(a, 1, 1, 1, 240)
           || test_reshape(a, 10, 1, 1, 24)
           || test_reshape(a, 3, 5, -233, 16)
           || test_reshape(a, 3, 8, -233, 10)
           || test_reshape(a, 8, 5, -233, 6)
           || test_reshape(a, 2, 5, -233, -1)
           || test_reshape(a, -1, 5, -233, 4)
           || test_reshape(a, 8, 30, -233, -233)
           || test_reshape(a, -1, 2, -233, -233)
           || test_reshape(a, 24, -1, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_7()
{
    ncnn::Mat a = RandomMat(210);

    return 0
           || test_reshape(a, 1, 1, 210, 1)
           || test_reshape(a, 5, 2, 7, 3)
           || test_reshape(a, 3, 5, -233, 14)
           || test_reshape(a, 3, 14, -233, 5)
           || test_reshape(a, 14, 5, -233, 3)
           || test_reshape(a, 2, 5, -233, -1)
           || test_reshape(a, -1, 5, -233, 2)
           || test_reshape(a, 6, 35, -233, -233)
           || test_reshape(a, -1, 7, -233, -233)
           || test_reshape(a, 21, -1, -233, -233)
           || test_reshape(a, -1, -233, -233, -233);
}

static int test_reshape_8()
{
    ncnn::Mat a = RandomMat(72);
    ncnn::Mat b = RandomMat(40, 72);
    ncnn::Mat c = RandomMat(34, 40, 72);
    ncnn::Mat d = RandomMat(11, 34, 10, 72);

    return 0
           || test_reshape(a, 0, -233, -233, -233)
           || test_reshape(b, 0, -1, -233, -233)
           || test_reshape(b, -1, 0, -233, -233)
           || test_reshape(c, 4, 0, -233, -1)
           || test_reshape(c, 0, -1, -233, 4)
           || test_reshape(c, -1, 4, -233, 0)
           || test_reshape(c, 0, 0, -233, -1)
           || test_reshape(c, 0, -1, -233, 0)
           || test_reshape(c, -1, 0, -233, 0)
           || test_reshape(d, 0, 9, 16, -1)
           || test_reshape(d, 9, 0, -1, 16)
           || test_reshape(d, 16, -1, 0, 9)
           || test_reshape(d, 22, 10, -1, 0)
           || test_reshape(d, 0, 0, -1, 18)
           || test_reshape(d, -1, 17, 0, 0)
           || test_reshape(d, 22, 0, -1, 0)
           || test_reshape(d, 0, 0, 0, -1)
           || test_reshape(d, 0, 0, -1, 0)
           || test_reshape(d, 0, -1, 0, 0)
           || test_reshape(d, -1, 0, 0, 0);
}

static int test_reshape_9()
{
    ncnn::Mat a = RandomMat(1, 19, 15, 18);

    return test_reshape(a, 19, 15, -233, 18);
}

#if NCNN_CUDA
static int test_reshape_cuda_vector(const ncnn::Mat& input, bool expect_view)
{
    ncnn::ParamDict pd;
    pd.set(0, -1);
    ncnn::Option opt;
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(ncnn::LayerType::Reshape));
    std::unique_ptr<ncnn::Layer> gpu(ncnn::create_layer_cuda(ncnn::LayerType::Reshape));
    ncnn::Mat ref;
    if (!cpu || cpu->load_param(pd) || cpu->forward(input, ref, opt) || ref.empty()
            || !gpu || !gpu->support_cuda || gpu->load_param(pd))
        return -1;

    opt.use_cuda = true;
    std::vector<ncnn::CudaMat> inputs(1, ncnn::CudaMat(input));
    std::vector<ncnn::CudaMat> outputs(1);
    ncnn::CudaMat first;
    ncnn::Mat got(ref.w);
    const size_t bytes = ref.w * sizeof(float);
    for (int pass = 0; pass < 2; pass++)
    {
        int ret = pass == 0 ? gpu->forward(inputs[0], outputs[0], opt) : gpu->forward(inputs, outputs, opt);
        if (ret != 0)
            return -1;

        // Inspect the device tensor before a host download can recreate its unused axes.
        const ncnn::CudaMat& out = outputs[0];
        if (out.dims != ref.dims || out.w != ref.w || out.h != ref.h || out.d != ref.d || out.c != ref.c)
        {
            fprintf(stderr, "Reshape to vector input=(%d,%d,%d,%d) expected dims,w,h,d,c=%d,%d,%d,%d,%d got %d,%d,%d,%d,%d\n",
                    input.w, input.h, input.d, input.c, ref.dims, ref.w, ref.h, ref.d, ref.c,
                    out.dims, out.w, out.h, out.d, out.c);
            return -1;
        }
        if (out.empty() || !out.gpu_data || (out.gpu_data == inputs[0].gpu_data) != expect_view)
            return -1;
        if (pass == 1 && out.gpu_data != first.gpu_data)
        {
            fprintf(stderr, "Reshape to vector failed to reuse %d-element output\n", ref.w);
            return -1;
        }
        if (ncnn::cudaMemcpy(got.data, out.gpu_data, bytes, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess || CompareMat(ref, got, 0.f))
            return -1;

        if (pass == 0)
        {
            // Keep the allocation live and require the copy path to refill it on reuse.
            first = out;
            if (!expect_view && ncnn::cudaMemset(first.gpu_data, 0, bytes) != ncnn::cudaSuccess)
                return -1;
        }
    }
    return 0;
}

static int test_reshape_cuda_view_lifetime()
{
    ncnn::Mat a(80, 80, 144);
    for (int i = 0; i < a.total(); i++)
        a[i] = (float)(i % 251) * 0.125f;

    ncnn::ParamDict pd;
    pd.set(0, -1);
    pd.set(1, 144);

    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(ncnn::LayerType::Reshape));
    if (!op || op->load_param(pd) != 0)
        return -1;

    ncnn::Option opt;
    opt.use_cuda = true;

    ncnn::CudaMat a_cuda(a);
    std::vector<ncnn::CudaMat> inputs(1);
    std::vector<ncnn::CudaMat> outputs(1);
    inputs[0] = a_cuda;

    ncnn::CudaMat view;
    {
        if (op->forward(inputs, outputs, opt) != 0 || outputs[0].empty())
            return -1;

        if (outputs[0].w != 6400 || outputs[0].h != 144 || outputs[0].gpu_data != a_cuda.gpu_data)
        {
            fprintf(stderr, "test_reshape_cuda_view_lifetime expected a shared view output=(%d %d %d %d) output_ptr=%p input_ptr=%p input_cstep=%zu\n",
                    outputs[0].w, outputs[0].h, outputs[0].d, outputs[0].c,
                    outputs[0].gpu_data, a_cuda.gpu_data, a_cuda.cstep);
            return -1;
        }

        view = outputs[0];
    }

    inputs.clear();
    a_cuda.release();

    ncnn::Mat out(6400, 144);
    if (ncnn::cudaMemcpy(out.data, view.gpu_data, out.total() * out.elemsize, ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
        return -1;

    float max_error = 0.f;
    for (int i = 0; i < a.total(); i++)
    {
        const float diff = a[i] - out[i];
        const float abs_diff = diff < 0.f ? -diff : diff;
        if (abs_diff > max_error)
            max_error = abs_diff;
    }

    if (max_error != 0.f)
    {
        fprintf(stderr, "test_reshape_cuda_view_lifetime max_error=%f\n", max_error);
        return -1;
    }

    fprintf(stderr, "test_reshape_cuda_view_lifetime max_error=%f\n", max_error);
    return 0;
}
#endif // NCNN_CUDA

static int test_reshape_10()
{
    ncnn::Mat small = RandomMat(8, 8, 144);
    ncnn::Mat medium = RandomMat(40, 40, 144);
    ncnn::Mat detection_head = RandomMat(80, 80, 144);
    ncnn::Mat large = RandomMat(160, 160, 144);
    ncnn::Mat padded_cstep = RandomMat(83, 79, 144);

    return 0
           || test_reshape(small, -1, 144, -233, -233)
           || test_reshape(medium, -1, 144, -233, -233)
           || test_reshape(detection_head, -1, 144, -233, -233)
           || test_reshape(large, -1, 144, -233, -233)
           || test_reshape(padded_cstep, -1, 144, -233, -233);
}

#if NCNN_VALIDATION
static int test_reshape_load_param()
{
    ncnn::ParamDict empty;
    if (test_layer_param(ncnn::LayerType::Reshape, empty, -1) != 0
            || test_layer_param(ncnn::LayerType::Reshape, empty, 0, -233, -1) != 0)
        return -1;

    ncnn::ParamDict expr;
    expr.set(6, "1,1");
    if (test_layer_param(ncnn::LayerType::Reshape, expr, 0) != 0)
        return -1;

    ncnn::ParamDict base;
    base.set(0, -1);
    if (test_layer_param(ncnn::LayerType::Reshape, base, 0) != 0)
        return -1;

    ncnn::ParamDict pd = base;

    pd.set(6, "1,1,1,1,1");
    if (test_layer_param(ncnn::LayerType::Reshape, pd, -1) != 0)
        return -1;
#if NCNN_BATCH
    pd.set(13, 0);
    if (test_layer_param(ncnn::LayerType::Reshape, pd, 0) != 0)
        return -1;
#endif
    pd.set(6, "1,1,1,1,1,1");
    return test_layer_param(ncnn::LayerType::Reshape, pd, -1);
}
#endif // NCNN_VALIDATION

int main()
{
    SRAND(7767517);

    return 0
           || test_reshape_0()
           || test_reshape_1()
           || test_reshape_2()
           || test_reshape_3()
           || test_reshape_4()
           || test_reshape_5()
           || test_reshape_6()
           || test_reshape_7()
           || test_reshape_8()
           || test_reshape_9()
           || test_reshape_10()
#if NCNN_CUDA
           || test_reshape_cuda_view_lifetime()
           || test_reshape_cuda_vector(RandomMat(960), true)
           || test_reshape_cuda_vector(RandomMat(1), true)
           || test_reshape_cuda_vector(RandomMat(3, 5, 64), false)
#endif // NCNN_CUDA
#if NCNN_VALIDATION
           || test_reshape_load_param()
#endif // NCNN_VALIDATION
           ;
}
