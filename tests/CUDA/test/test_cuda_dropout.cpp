// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_dropout {

using namespace cuda_test;

extern const char layer[] = "Dropout";

static int test_cuda_dropout(const ncnn::Mat& a, float scale)
{
    ncnn::ParamDict pd;
    pd.set(0, scale);
    return test_layer(layer, pd, {}, a, "scale=%g", scale);
}

static int test_cuda_dropout_scale()
{
    const ncnn::Mat a = RandomMat(129);
    const ncnn::Mat b = RandomMat(7, 5, 3);

    return 0
           || test_cuda_dropout(a, 1.f)
           || test_cuda_dropout(b, 1.f)
           || test_cuda_dropout(a, 0.25f)
           || test_cuda_dropout(b, 0.25f)
           || test_cuda_dropout(RandomMat(1), 0.f)
           || test_cuda_dropout(RandomMat(8), -0.75f)
           || test_cuda_dropout(RandomMat(17, 13), 0.75f)
           || test_cuda_dropout(RandomMat(17, 13, 3, 7), -1.125f)
           || test_cuda_dropout(RandomMat(64, 64, 16), 1.5f);
}

int run()
{
    if (current_precision() == Precision::int8)
    {
        ncnn::Mat bytes(256, (size_t)1u);
        for (int i = 0; i < bytes.w; i++)
            static_cast<signed char*>(bytes.data)[i] = (signed char)(i - 128);
        return test_cuda_dropout(bytes, 1.f)
               || test_cuda_dropout(RandomMat(129), 1.f)
               || test_cuda_dropout(RandomMat(7, 5, 3), 1.f)
               || test_cuda_dropout(RandomMat(17, 13, 3, 7), 1.f);
    }
    return test_cuda_dropout_scale();
}

} // namespace test_cuda_dropout
#endif // NCNN_CUDA
