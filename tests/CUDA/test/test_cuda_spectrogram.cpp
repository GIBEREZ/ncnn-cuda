// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_spectrogram {

using namespace cuda_test;

extern const char layer[] = "Spectrogram";

static int test_cuda_spectrogram(int width, int fft, int power, int center, int onesided)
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
    return test_layer(layer, pd, {}, RandomMat(width), "fft=%d power=%d center=%d onesided=%d",
                      fft, power, center, onesided);
}

static int test_cuda_spectrogram_power()
{
    return 0
           || test_cuda_spectrogram(39, 17, 0, 0, 0)
           || test_cuda_spectrogram(128, 16, 1, 1, 1)
           || test_cuda_spectrogram(255, 17, 2, 1, 0);
}

int run()
{
    return test_cuda_spectrogram_power();
}

} // namespace test_cuda_spectrogram
#endif // NCNN_CUDA
