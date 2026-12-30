// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_reorg {

using namespace cuda_test;

extern const char layer[] = "Reorg";

static int test_cuda_reorg(const ncnn::Mat& a, int stride, int mode)
{
    ncnn::ParamDict pd;
    pd.set(0, stride);
    pd.set(1, mode);
    return test_layer(layer, pd, {}, a, "stride=%d mode=%d", stride, mode);
}

static int test_cuda_reorg_mode()
{
    return 0
           || test_cuda_reorg(RandomMat(8, 6, 3), 2, 0)
           || test_cuda_reorg(RandomMat(8, 6, 3), 2, 1)
           || test_cuda_reorg(RandomMat(1, 1, 1), 1, 0)
           || test_cuda_reorg(RandomMat(7, 5, 3), 2, 1)
           || test_cuda_reorg(make_input(ncnn::Mat(13, 11, 5), 127.f), 3, 0)
           || test_cuda_reorg(RandomMat(9, 9, 3), 3, 1)
           || test_cuda_reorg(RandomMat(17, 11, 3), 4, 0)
           || test_cuda_reorg(RandomMat(16, 12, 3), 4, 1)
           || test_cuda_reorg(RandomMat(11, 13, 2), 5, 0);
}

int run()
{
    return test_cuda_reorg_mode();
}

} // namespace test_cuda_reorg
#endif // NCNN_CUDA
