// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace perf_cuda_spectrogram {

using namespace cuda_test;

extern const char layer[] = "Spectrogram";

static void perf_spectrogram(int width, int fft, int power, int center, int onesided)
{
    ncnn::ParamDict pd;
    pd.set(0, fft);
    pd.set(1, power);
    pd.set(2, fft / 4);
    pd.set(3, fft);
    pd.set(4, 1);
    pd.set(5, center);
    pd.set(6, 2);
    pd.set(8, onesided);
    perf_layer(layer, pd, {}, RandomMat(width), "fft=%d power=%d center=%d onesided=%d",
                      fft, power, center, onesided);
}

int run()
{
    perf_spectrogram(16000, 256, 1, 1, 1);
    perf_spectrogram(4096, 128, 2, 0, 1);

    return 0;
}

} // namespace perf_cuda_spectrogram
#endif // NCNN_CUDA
