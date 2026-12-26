// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_log {

using namespace cuda_test;

extern const char layer[] = "Log";

static int test_cuda_log(int w, int h, float base)
{
    ncnn::ParamDict pd;
    pd.set(0, base);
    pd.set(1, 0.5f);
    pd.set(2, 1.25f);
    return test_layer(layer, pd, {}, RandomMat(w, h), "base=%g", base);
}

static int test_cuda_log_base()
{
    return 0
           || test_cuda_log(1, 1, -1.f)
           || test_cuda_log(17, 13, -1.f)
           || test_cuda_log(19, 7, 2.f)
           || test_cuda_log(32, 8, 10.f);
}

int run()
{
    return test_cuda_log_base();
}

} // namespace test_cuda_log
#endif // NCNN_CUDA
