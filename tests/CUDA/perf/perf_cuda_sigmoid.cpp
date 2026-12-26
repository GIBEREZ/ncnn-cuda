// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_sigmoid {

using namespace cuda_test;

extern const char layer[] = "Sigmoid";

static void perf_sigmoid(int w, int h, int c)
{
    perf_layer(layer, {}, {}, RandomMat(w, h, c));
}

int run()
{
    perf_sigmoid(55, 57, 64);
    perf_sigmoid(28, 28, 128);

    return 0;
}

} // namespace perf_cuda_sigmoid
#endif // NCNN_CUDA
