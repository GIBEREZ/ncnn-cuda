// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_sdpa {

using namespace cuda_test;

extern const char layer[] = "SDPA";

static int test_cuda_sdpa(int heads, int kv_heads, int tokens, int past)
{
    const int width = 32;
    ncnn::ParamDict pd;
    pd.set(5, 1);
    pd.set(7, 1);
    std::vector<ncnn::Mat> inputs(6);
    inputs[0] = RandomMat(width, tokens, heads);
    inputs[1] = RandomMat(width, tokens, kv_heads);
    inputs[2] = RandomMat(width, tokens, kv_heads);

    ncnn::Mat mask(past + tokens, tokens);
    for (int i = 0; i < tokens; ++i)
    {
        float* row = mask.row(i);
        for (int j = 0; j < mask.w; ++j)
            row[j] = j <= past + i ? 0.f : -10000.f;
    }
    inputs[3] = mask;
    if (past > 0)
    {
        inputs[4] = RandomMat(width, past, kv_heads);
        inputs[5] = RandomMat(width, past, kv_heads);
    }
    return test_layer(layer, pd, {}, inputs, 3, "heads=%d kv_heads=%d tokens=%d past=%d",
                      heads, kv_heads, tokens, past);
}

static int test_cuda_sdpa_prefill()
{
    return 0
           || test_cuda_sdpa(2, 2, 7, 0)
           || test_cuda_sdpa(4, 2, 17, 0);
}

static int test_cuda_sdpa_decode()
{
    return 0
           || test_cuda_sdpa(4, 2, 1, 7)
           || test_cuda_sdpa(4, 1, 1, 17);
}

static int test_cuda_sdpa_chunk()
{
    return 0
           || test_cuda_sdpa(4, 2, 5, 9);
}

int run()
{
    return 0
           || test_cuda_sdpa_prefill()
           || test_cuda_sdpa_decode()
           || test_cuda_sdpa_chunk();
}

} // namespace test_cuda_sdpa
#endif // NCNN_CUDA
