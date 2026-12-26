// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_packing {

using namespace cuda_test;

extern const char layer[] = "Packing";

static int test_cuda_packing(const ncnn::Mat& a, int outpack)
{
    ncnn::ParamDict pd;
    pd.set(0, outpack);
    pd.set(1, 0);
    return test_layer(layer, pd, {}, a, "pack=%d to %d", a.elempack, outpack);
}

static int test_cuda_packing_lanes()
{
    const ncnn::Mat a = RandomMat(7, 5, 8);
    ncnn::Mat packed;
    ncnn::convert_packing(a, packed, 4, fp32_options());
    if (packed.empty() || packed.elempack != 4) return 1;

    return 0
           || test_cuda_packing(a, 4)
           || test_cuda_packing(packed, 1)
           || test_cuda_packing(packed, 8);
}

int run()
{
    return test_cuda_packing_lanes();
}

} // namespace test_cuda_packing
#endif // NCNN_CUDA
