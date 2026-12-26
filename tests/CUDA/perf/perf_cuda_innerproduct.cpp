// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_innerproduct {

using namespace cuda_test;

extern const char layer[] = "InnerProduct";

static void perf_innerproduct(int width, int outputs)
{
    const int size = width * outputs;
    ncnn::ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, 1);
    pd.set(2, size);
    pd.set(8, current_precision() == Precision::int8 ? 1 : 0);

    const auto weights = make_linear_weights(size, outputs, outputs);
    perf_layer(layer, pd, weights, RandomMat(width), "outputs=%d", outputs);
}

int run()
{
    perf_innerproduct(513, 257);
    perf_innerproduct(2048, 1024);

    return 0;
}

} // namespace perf_cuda_innerproduct
#endif // NCNN_CUDA
