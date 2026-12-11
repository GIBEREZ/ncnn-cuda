// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_PERF_CUDA_UTIL_H
#define NCNN_PERF_CUDA_UTIL_H

#include "platform.h"
#if NCNN_CUDA
#include <string>
namespace ncnn { class Mat; }
#endif

namespace layer_perf {

enum class Precision { fp32, fp16, bf16, int8 };

enum class Status { passed, skipped, failed, unmeasured };

struct Timing
{
    Status status;
    double ms;
    const char* reason;
};

#if NCNN_CUDA
long long run_suite_process(const char* executable, const char* suite, const std::string& directory, int first_row, bool details, unsigned precision_mask);

const char* precision_name(Precision precision);
ncnn::Mat make_input(ncnn::Mat shape, float amplitude = 1.f, float offset = 0.f, unsigned phase = 0);
Precision current_precision();
const bool* enabled_precisions();
void select_precision(Precision precision);
int for_precisions(const bool enabled[4], void (*cases)());

void record_case(const char* layer, const char* description, int input_pack, const char* storage, const char* operation,
                 const char* accumulation, Timing cpu, Timing cuda, Timing vulkan, Timing cuda_repeat);
#endif

} // namespace layer_perf
#endif // NCNN_PERF_CUDA_UTIL_H
