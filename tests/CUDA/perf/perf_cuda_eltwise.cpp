// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_eltwise {

using namespace cuda_test;

extern const char layer[] = "Eltwise";

static const char* eltwise_op_name(int op_type)
{
    static const char* names[] = {"Prod", "Sum", "Max"};
    return op_type >= 0 && op_type < 3 ? names[op_type] : "Unknown";
}

static void perf_eltwise(const ncnn::Mat& a, const ncnn::Mat& b, int op_type)
{
    ncnn::ParamDict pd;
    pd.set(0, op_type);
    pd.set(1, ncnn::Mat());

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = a;
    inputs[1] = b;

    perf_layer(layer, pd, weights, inputs, 1, "%s", eltwise_op_name(op_type));
}

int run()
{
    const ncnn::Mat a = make_input(ncnn::Mat(56, 56, 64));
    const ncnn::Mat b = make_input(ncnn::Mat(56, 56, 64), 1.f, 0.f, 31);

    perf_eltwise(a, b, 0);
    perf_eltwise(a, b, 1);
    perf_eltwise(a, b, 2);
    perf_eltwise(make_input(ncnn::Mat(28, 28, 128)), make_input(ncnn::Mat(28, 28, 128), 1.f, 0.f, 31), 1);
    perf_eltwise(make_input(ncnn::Mat(100000)), make_input(ncnn::Mat(100000), 1.f, 0.f, 31), 1);
    return 0;
}

} // namespace perf_cuda_eltwise
#endif // NCNN_CUDA
