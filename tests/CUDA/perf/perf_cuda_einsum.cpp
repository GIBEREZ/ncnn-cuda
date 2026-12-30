// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_einsum {

using namespace cuda_test;

extern const char layer[] = "Einsum";

static ncnn::ParamDict equation(const std::string& text)
{
    ncnn::Mat codes((int)text.size());
    int* dst = codes;
    for (size_t i = 0; i < text.size(); ++i)
        dst[i] = text[i];
    ncnn::ParamDict pd;
    pd.set(0, codes);
    return pd;
}

static void perf_einsum(const char* text, const std::vector<ncnn::Mat>& inputs)
{
    perf_layer(layer, equation(text), {}, inputs, 1, "equation=%s", text);
}

int run()
{
    perf_einsum("ii", {RandomMat(1025, 1025)});
    perf_einsum("ij->i", {RandomMat(4097, 128)});
    perf_einsum("ji->i", {RandomMat(129, 1024)});
    perf_einsum("ijk->i", {RandomMat(128, 64, 32)});
    perf_einsum("ikj->ij", {RandomMat(47, 23, 19)});
    perf_einsum("ij,j->i", {RandomMat(1024, 257), RandomMat(1024)});
    perf_einsum("i,j->ij", {RandomMat(255), RandomMat(127)});
    perf_einsum("ik,kj->ij", {RandomMat(128, 128), RandomMat(128, 128)});
    perf_einsum("ijl,ilk->ijk", {RandomMat(64, 48, 8), RandomMat(64, 64, 8)});
    perf_einsum("ik,jkl,il->ij", {RandomMat(15, 12), RandomMat(24, 15, 13), RandomMat(24, 12)});
    perf_einsum("imnj,kmln->ijkl", {RandomMat(7, 5, 3, 2), RandomMat(5, 17, 3, 11)});
    perf_einsum("i,j,k,l->ijkl", {RandomMat(5), RandomMat(3), RandomMat(17), RandomMat(31)});
    return 0;
}

} // namespace perf_cuda_einsum
#endif // NCNN_CUDA
