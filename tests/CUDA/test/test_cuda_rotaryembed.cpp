// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"
#include <cmath>

#if NCNN_CUDA
namespace test_cuda_rotaryembed {

using namespace cuda_test;

extern const char layer[] = "RotaryEmbed";

static int test_cuda_rotaryembed(const ncnn::Mat& a, int interleaved)
{
    ncnn::ParamDict pd;
    pd.set(0, interleaved);
    const int width = interleaved ? a.w : a.w / 2;
    ncnn::Mat cosine(width, a.h), sine(width, a.h);
    for (int i = 0; i < width * a.h; ++i)
    {
        const float angle = i * 0.03125f;
        cosine[i] = std::cos(angle);
        sine[i] = std::sin(angle);
    }
    return test_layer(layer, pd, {}, {a, cosine, sine}, 1, "interleaved=%d", interleaved);
}

static int test_cuda_rotaryembed_interleaved()
{
    return 0
           || test_cuda_rotaryembed(RandomMat(16, 7), 0)
           || test_cuda_rotaryembed(RandomMat(16, 7), 1)
           || test_cuda_rotaryembed(RandomMat(32, 5, 3), 0)
           || test_cuda_rotaryembed(RandomMat(32, 5, 3), 1);
}

int run()
{
    return test_cuda_rotaryembed_interleaved();
}

} // namespace test_cuda_rotaryembed
#endif // NCNN_CUDA
