// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"

enum GemmBias
{
    NoBias = -1,
    ScalarBias,
    PerRowVector,
    PerRowMatrix,
    FullMatrix,
    PerColumnMatrix
};

static ncnn::Mat gemm_perf_matrix(int w, int rows, bool channels, unsigned int seed)
{
    ncnn::Mat m = channels ? ncnn::Mat(w, 1, rows) : ncnn::Mat(w, rows);
    for (int r = 0; r < rows; r++)
    {
        float* ptr = channels ? (float*)m.channel(r) : m.row(r);
        for (int x = 0; x < w; x++)
        {
            seed = seed * 1664525u + 1013904223u;
            ptr[x] = ((int)(seed >> 16) - 32768) * (1.f / 65536.f);
        }
    }
    return m;
}

static void perf_gemm(const char* name, int M, int N, int K, bool transA, bool transB,
                      bool transOut, bool out3d, bool input3d, int constants, GemmBias broadcast,
                      float alpha = 0.75f, float beta = -0.625f)
{
    ncnn::ParamDict pd;
    pd.set(0, alpha);
    pd.set(1, beta);
    pd.set(2, (int)transA);
    pd.set(3, (int)transB);
    pd.set(4, (constants >> 0) & 1);
    pd.set(5, (constants >> 1) & 1);
    pd.set(6, (constants >> 2) & 1);
    if (constants)
    {
        pd.set(7, M);
        pd.set(8, N);
        pd.set(9, K);
    }
    pd.set(10, (int)broadcast);
    pd.set(11, (int)out3d);
    pd.set(13, 1);
    pd.set(14, (int)transOut);

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> inputs;
    (constants & 1 ? weights : inputs).push_back(gemm_perf_matrix(transA ? M : K, transA ? K : M, input3d, 1));
    (constants & 2 ? weights : inputs).push_back(gemm_perf_matrix(transB ? K : N, transB ? N : K, input3d, 2));
    if (broadcast != NoBias)
    {
        ncnn::Mat c;
        if (broadcast == ScalarBias)
            c = PerfMat(1, 0.25f);
        if (broadcast == PerRowVector)
            c = gemm_perf_matrix(M, 1, false, 3).reshape(M);
        if (broadcast == PerRowMatrix)
            c = gemm_perf_matrix(1, M, false, 3);
        if (broadcast == FullMatrix)
            c = gemm_perf_matrix(N, M, false, 3);
        if (broadcast == PerColumnMatrix)
            c = gemm_perf_matrix(N, 1, false, 3);
        (constants & 4 ? weights : inputs).push_back(c);
    }

    perf_layer("Gemm", pd, weights, inputs, 1,
               "%s M=%d N=%d K=%d transA=%d transB=%d outT=%d N1M=%d const=%d C=%d alpha=%g beta=%g",
               name, M, N, K, (int)transA, (int)transB, (int)transOut, (int)out3d, constants, (int)broadcast, alpha, beta);
}

int main()
{
    perf_gemm("ViT/Gemm_24", 145, 3072, 768, false, true, false, false, false, 6, PerColumnMatrix, 1.f, 1.f);
    perf_gemm("ViT/Gemm_26", 145, 768, 3072, false, true, false, false, false, 6, PerColumnMatrix, 1.f, 1.f);
    perf_gemm("dynamic-scalar", 1, 1, 1, false, false, false, false, false, 0, ScalarBias);
    perf_gemm("dynamic-no-C", 37, 53, 29, false, false, false, false, false, 0, NoBias);
    perf_gemm("dynamic-full-C", 31, 47, 19, true, true, true, true, true, 0, FullMatrix);
    perf_gemm("constant-A", 17, 65, 33, true, false, false, false, false, 1, PerRowVector);
    perf_gemm("constant-A/B", 33, 19, 25, false, true, true, false, false, 3, PerRowMatrix);
    perf_gemm("dynamic-dense", 128, 256, 128, false, false, false, false, false, 0, NoBias);
    perf_gemm("dynamic-padded-transpose", 19, 23, 65, true, true, true, true, true, 0, FullMatrix);
    return 0;
}
