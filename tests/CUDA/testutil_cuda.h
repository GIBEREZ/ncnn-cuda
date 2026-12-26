// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_TESTUTIL_CUDA_H
#define NCNN_TESTUTIL_CUDA_H

#include "common/backend.h"

#if NCNN_CUDA
namespace cuda_test {

// The runner resets the generator for every suite and precision.
ncnn::Mat RandomMat(int w);
ncnn::Mat RandomMat(int w, int h);
ncnn::Mat RandomMat(int w, int h, int c);
ncnn::Mat RandomMat(int w, int h, int d, int c);
ncnn::Mat IntArray(int a);
ncnn::Mat IntArray(int a, int b);
ncnn::Mat IntArray(int a, int b, int c);
ncnn::Mat IntArray(int a, int b, int c, int d);

Precision current_precision();
bool int8_enabled();

// Filter, bias and optional per-output (or per-group) and input INT8 scales.
std::vector<ncnn::Mat> make_linear_weights(int count, int outputs, int scale_count);
int test_check(const char* name, int (*check)(Precision));

// Cases describe parameters and host tensors. The framework owns precision
// conversion, stream lifetime, shape hints, verification and measurement.
int test_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
               const ncnn::Mat& input, const char* format = nullptr, ...);
int test_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
               const std::vector<ncnn::Mat>& inputs, int outputs, const char* format = nullptr, ...);

void perf_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                const ncnn::Mat& input, const char* format = nullptr, ...);
void perf_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                const std::vector<ncnn::Mat>& inputs, int outputs, const char* format = nullptr, ...);

} // namespace cuda_test
#endif // NCNN_CUDA
#endif // NCNN_TESTUTIL_CUDA_H
