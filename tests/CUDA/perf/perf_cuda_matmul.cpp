// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_matmul {

using namespace cuda_test;

extern const char layer[] = "MatMul";

static void perf_matmul(const ncnn::Mat& a, const ncnn::Mat& b, int transB)
{
    ncnn::ParamDict pd;
    pd.set(0, transB);

    std::vector<ncnn::Mat> inputs(2);
    inputs[0] = make_input(a);
    inputs[1] = make_input(b, 0.5f, 0.f, 31);
    std::vector<ncnn::Mat> weights;

    perf_layer(layer, pd, weights, inputs, 1, "transB=%d", transB);
}

int run()
{
    // Vector promotion and removal of the singleton output axis.
    perf_matmul(ncnn::Mat(127), ncnn::Mat(127), 0);
    perf_matmul(ncnn::Mat(768), ncnn::Mat(3072, 768), 0);
    perf_matmul(ncnn::Mat(63), ncnn::Mat(63, 37, 5), 1);
    perf_matmul(ncnn::Mat(31), ncnn::Mat(17, 31, 3, 5), 0);
    perf_matmul(ncnn::Mat(768, 3072), ncnn::Mat(768), 0);
    perf_matmul(ncnn::Mat(63, 37, 5), ncnn::Mat(63), 0);
    perf_matmul(ncnn::Mat(31, 17, 3, 5), ncnn::Mat(31), 0);

    // Dynamic matrix operands, including partial tiles and both B layouts.
    perf_matmul(ncnn::Mat(31, 13), ncnn::Mat(17, 31), 0);
    perf_matmul(ncnn::Mat(128, 128), ncnn::Mat(128, 256), 1);
    perf_matmul(ncnn::Mat(512, 512), ncnn::Mat(512, 512), 0);

    // Shared operands, per-head attention scores and weighted values.
    perf_matmul(ncnn::Mat(64, 32), ncnn::Mat(64, 128, 8), 1);
    perf_matmul(ncnn::Mat(64, 32, 8), ncnn::Mat(128, 64), 0);
    perf_matmul(ncnn::Mat(64, 1, 8), ncnn::Mat(64, 512, 8), 1);
    perf_matmul(ncnn::Mat(64, 128, 8), ncnn::Mat(64, 128, 8), 1);
    perf_matmul(ncnn::Mat(128, 128, 8), ncnn::Mat(64, 128, 8), 0);

    // In 4D the last two batch axes can broadcast independently.
    perf_matmul(ncnn::Mat(31, 13), ncnn::Mat(17, 31, 3, 5), 0);
    perf_matmul(ncnn::Mat(31, 13, 3, 5), ncnn::Mat(31, 17), 1);
    perf_matmul(ncnn::Mat(31, 13, 3), ncnn::Mat(31, 17, 1, 5), 1);
    perf_matmul(ncnn::Mat(31, 13, 1, 5), ncnn::Mat(17, 31, 3), 0);
    perf_matmul(ncnn::Mat(32, 16, 4, 1), ncnn::Mat(32, 32, 1, 8), 1);
    perf_matmul(ncnn::Mat(64, 32, 4, 8), ncnn::Mat(64, 64, 4, 8), 0);
    return 0;
}

} // namespace perf_cuda_matmul
#endif // NCNN_CUDA
