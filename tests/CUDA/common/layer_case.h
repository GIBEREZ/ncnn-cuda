// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_LAYER_CASE_H
#define NCNN_CUDA_LAYER_CASE_H

#include "backend.h"

#if NCNN_CUDA
#include <initializer_list>

namespace cuda_test {

// Borrows the encoded input, model and CPU reference for one synchronous run.
struct LayerCase
{
    const char* layer;
    Precision precision;
    const ncnn::ParamDict& params;
    const std::vector<ncnn::Mat>& weights;
    const std::vector<ncnn::Mat>& inputs;
    const std::vector<ncnn::Mat>& reference;
    const CaseOptions& options;
};

bool named(std::string_view layer, std::initializer_list<std::string_view> names);
bool native_quantization(std::string_view layer);
bool quantized_model(std::string_view layer, const ncnn::ParamDict& pd);
bool gemm_w8a8(std::string_view layer, const ncnn::ParamDict& pd);
std::string requested_storage(std::string_view layer, Precision precision, const ncnn::ParamDict& pd);
PrecisionInfo cuda_precision(const LayerCase& c, const ncnn::Option& opt, bool inplace);
bool matches(const ncnn::Mat& actual, const ncnn::Mat& reference, const LayerCase& c,
             float* max_abs_error = nullptr, bool exact = false);

} // namespace cuda_test
#endif // NCNN_CUDA
#endif // NCNN_CUDA_LAYER_CASE_H
