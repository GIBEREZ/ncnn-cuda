// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_binaryop {

using namespace cuda_test;

extern const char layer[] = "BinaryOp";

static void perf_binaryop(const ncnn::Mat& a, const ncnn::Mat& b, int op)
{
    ncnn::ParamDict pd;
    pd.set(0, op);
    perf_layer(layer, pd, {}, {a, b}, 1, "op=%d", op);
}

int run()
{
    perf_binaryop(RandomMat(55, 57, 64), RandomMat(55, 57, 64), 0);
    perf_binaryop(RandomMat(28, 28, 128), RandomMat(1, 1, 128), 2);

    return 0;
}

} // namespace perf_cuda_binaryop
#endif // NCNN_CUDA
