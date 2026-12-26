// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_TEST_OPTIONS_H
#define NCNN_CUDA_TEST_OPTIONS_H

#include "platform.h"

#if NCNN_CUDA
#include <string>
#include <vector>

namespace cuda_test {

struct RunOptions
{
    unsigned mask = 1;
    unsigned seed = 7767517u;
    std::string json;
    bool details = false;
    bool strict = false;
    bool list = false;
    std::vector<std::string> suites;
};

int parse_options(int argc, char** argv, bool perf, RunOptions& opt);

} // namespace cuda_test
#endif // NCNN_CUDA
#endif // NCNN_CUDA_TEST_OPTIONS_H
