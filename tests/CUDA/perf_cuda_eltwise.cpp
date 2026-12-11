// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_eltwise {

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

    perf_layer("Eltwise", pd, weights, inputs, 1, "%s", eltwise_op_name(op_type));
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        const ncnn::Mat a = layer_perf::make_input(ncnn::Mat(56, 56, 64));
        const ncnn::Mat b = layer_perf::make_input(ncnn::Mat(56, 56, 64), 1.f, 0.f, 31);

        perf_eltwise(a, b, 0);
        perf_eltwise(a, b, 1);
        perf_eltwise(a, b, 2);
        perf_eltwise(layer_perf::make_input(ncnn::Mat(28, 28, 128)), layer_perf::make_input(ncnn::Mat(28, 28, 128), 1.f, 0.f, 31), 1);
        perf_eltwise(layer_perf::make_input(ncnn::Mat(100000)), layer_perf::make_input(ncnn::Mat(100000), 1.f, 0.f, 31), 1);
    });
}

} // namespace perf_cuda_eltwise

int main()
{
    return perf_cuda_eltwise::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
