// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
namespace test_cuda_spectrogram {

using namespace cuda_test;

extern const char layer[] = "Spectrogram";

static int test_cuda_spectrogram(int width, int fft, int power, int center, int onesided,
                                 int hop = 0, int win = 0, int window = 1, int pad = 2, int norm = 0)
{
    ncnn::ParamDict pd;
    pd.set(0, fft);
    pd.set(1, power);
    if (!hop) hop = fft / 4;
    if (!win) win = fft;
    pd.set(2, hop);
    pd.set(3, win);
    pd.set(4, window);
    pd.set(5, center);
    pd.set(6, pad);
    pd.set(7, norm);
    pd.set(8, onesided);
    return test_layer(layer, pd, {}, RandomMat(width), "fft=%d power=%d center=%d onesided=%d hop=%d win=%d window=%d pad=%d norm=%d",
                      fft, power, center, onesided, hop, win, window, pad, norm);
}

static int test_cuda_spectrogram_power()
{
    return 0
           || test_cuda_spectrogram(39, 17, 0, 0, 0)
           || test_cuda_spectrogram(128, 16, 1, 1, 1)
           || test_cuda_spectrogram(255, 17, 2, 1, 0);
}

static int test_cuda_spectrogram_window()
{
    // Single sample, minimum reflect length, both asymmetric window margins and all pad modes.
    return 0
           || test_cuda_spectrogram(1, 1, 0, 1, 0, 1, 1, 0, 0, 0)
           || test_cuda_spectrogram(2, 2, 1, 0, 1, 1, 2, 0, 0, 1)
           || test_cuda_spectrogram(3, 4, 0, 1, 0, 1, 3, 2, 2, 2)
           || test_cuda_spectrogram(9, 17, 0, 1, 0, 2, 14, 2, 2, 1)
           || test_cuda_spectrogram(39, 17, 0, 0, 0, 7, 15, 0, 0, 1)
           || test_cuda_spectrogram(128, 10, 0, 1, 1, 2, 7, 1, 1, 1)
           || test_cuda_spectrogram(255, 17, 1, 0, 1, 14, 17, 2, 0, 0)
           || test_cuda_spectrogram(124, 55, 2, 1, 0, 12, 55, 1, 2, 2)
           || test_cuda_spectrogram(101, 64, 2, 1, 0, 11, 53, 2, 0, 1);
}

static int test_cuda_spectrogram_sizes()
{
    // Real and complex outputs, frequency mirroring, multiple blocks, and the shared-memory limit.
    return 0
           || test_cuda_spectrogram(257, 96, 1, 1, 0, 27, 83, 0, 1, 2)
           || test_cuda_spectrogram(4096, 128, 2, 0, 1)
           || test_cuda_spectrogram(16000, 256, 1, 1, 1)
           || test_cuda_spectrogram(781, 256, 0, 1, 0, 71, 211, 2, 2, 2)
           || test_cuda_spectrogram(1373, 400, 0, 1, 1, 160, 400, 1, 2, 1)
           || test_cuda_spectrogram(1031, 512, 2, 0, 0, 188, 451, 1, 0, 2)
           || test_cuda_spectrogram(1024, 1024, 1, 0, 1, 256, 1024, 1, 0, 1)
           || test_cuda_spectrogram(4096, 4096, 0, 0, 0, 512, 4096, 1, 0, 1)
           || test_cuda_spectrogram(4097, 4097, 1, 0, 1, 512, 4097, 2, 0, 1);
}

int run()
{
    return test_cuda_spectrogram_power()
           || test_cuda_spectrogram_window()
           || test_cuda_spectrogram_sizes();
}

} // namespace test_cuda_spectrogram
#endif // NCNN_CUDA
