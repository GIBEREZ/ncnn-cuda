// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_TEST_RUNNER_H
#define NCNN_CUDA_TEST_RUNNER_H

#include "backend.h"
#include "options.h"

#if NCNN_CUDA
#include <iosfwd>

namespace cuda_test {

struct Suite
{
    const char* name;
    const char* layer;
    int (*run)();
};

enum class Mode { test, perf };

struct Session
{
    const Suite& suite;
    const RunOptions& options;
    Mode mode;
    Precision precision;
    std::ostream& results;
    int passed = 0;
    int failed = 0;
    int skipped = 0;
    int vulkan = 0;
    int paired = 0;
    float max_abs_error = 0.f;
    std::vector<std::string> paths;
};

int run_cases(Session& session);
long long run_suite_process(const char* executable, const char* suite, const std::string& dir, const RunOptions& opt);
int run_suites(int argc, char** argv, Mode mode, const std::vector<Suite>& suites);

} // namespace cuda_test
#endif // NCNN_CUDA
#endif // NCNN_CUDA_TEST_RUNNER_H
