// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_argmax {

using namespace cuda_test;

extern const char layer[] = "ArgMax";

static int test_cuda_argmax(int size, int topk, int values)
{
    ncnn::Mat a(size);
    // CPU ArgMax scans Mat::total(). The async upload copies only valid elements.
    // Keep the padding below every valid input so it cannot win a tie.
    for (size_t i = size; i < a.total(); i++)
        ((float*)a.data)[i] = -1.f;
    for (int i = 0; i < size; ++i)
        a[i] = float((i * 37 + 11) % size);

    ncnn::ParamDict pd;
    pd.set(0, values);
    pd.set(1, topk);
    return test_layer(layer, pd, {}, a, "topk=%d values=%d", topk, values);
}

static int test_cuda_argmax_topk()
{
    return 0
           || test_cuda_argmax(1, 1, 0)
           || test_cuda_argmax(17, 3, 0)
           || test_cuda_argmax(257, 5, 1);
}

int run()
{
    return test_cuda_argmax_topk();
}

} // namespace test_cuda_argmax
#endif // NCNN_CUDA
