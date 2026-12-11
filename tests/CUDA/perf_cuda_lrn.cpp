// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_lrn {

static void perf_lrn(const ncnn::Mat& a, int region_type, int local_size, float alpha, float beta, float bias)
{
    ncnn::ParamDict pd;
    pd.set(0, region_type);
    pd.set(1, local_size);
    pd.set(2, alpha);
    pd.set(3, beta);
    pd.set(4, bias);

    std::vector<ncnn::Mat> weights;

    perf_layer("LRN", pd, weights, a, "type=%d size=%d alpha=%.2f beta=%.2f bias=%.2f",
               region_type, local_size, alpha, beta, bias);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        const ncnn::Mat a = layer_perf::make_input(ncnn::Mat(56, 56, 64));
        perf_lrn(a, 0, 5, 1.f, 0.75f, 1.f);
        perf_lrn(a, 1, 3, 1.f, 0.75f, 1.f);
        perf_lrn(layer_perf::make_input(ncnn::Mat(28, 28, 128)), 0, 5, 1.f, 0.75f, 1.f);
        perf_lrn(layer_perf::make_input(ncnn::Mat(14, 14, 256)), 1, 3, 0.6f, 0.4f, 2.4f);
    });
}

} // namespace perf_cuda_lrn

int main()
{
    return perf_cuda_lrn::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
