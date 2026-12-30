// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_inversespectrogram {

using namespace cuda_test;

extern const char layer[] = "InverseSpectrogram";

static ncnn::ParamDict transform(int n, int returns, int hop, int win, int window, int center, int norm)
{
    ncnn::ParamDict pd;
    pd.set(0, n);
    pd.set(1, returns);
    pd.set(2, hop);
    pd.set(3, win);
    pd.set(4, window);
    pd.set(5, center);
    pd.set(7, norm);
    return pd;
}

static void perf_inversespectrogram(int frames, int n, bool onesided, int returns, int hop, int win, int window, int center, int norm)
{
    const ncnn::ParamDict pd = transform(n, returns, hop, win, window, center, norm);
    perf_layer(layer, pd, {}, RandomMat(2, frames, onesided ? n / 2 + 1 : n),
                      "n_fft=%d onesided=%d returns=%d hop=%d win=%d window=%d center=%d normalized=%d",
                      n, (int)onesided, returns, hop, win, window, center, norm);
}

int run()
{
    perf_inversespectrogram(39, 17, true, 0, 7, 15, 0, 0, 1);
    perf_inversespectrogram(124, 55, true, 2, 12, 55, 1, 1, 2);
    perf_inversespectrogram(129, 64, false, 0, 16, 64, 0, 0, 0);
    perf_inversespectrogram(65, 128, true, 1, 32, 111, 1, 1, 2);
    perf_inversespectrogram(33, 256, false, 2, 64, 256, 2, 1, 1);
    perf_inversespectrogram(17, 400, true, 1, 160, 400, 1, 1, 0);
    perf_inversespectrogram(17, 512, true, 1, 128, 512, 1, 1, 0);
    perf_inversespectrogram(5, 1024, false, 0, 256, 1024, 2, 1, 1);
    return 0;
}

} // namespace perf_cuda_inversespectrogram
#endif // NCNN_CUDA
