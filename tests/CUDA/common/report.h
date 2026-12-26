// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_TEST_REPORT_H
#define NCNN_CUDA_TEST_REPORT_H

#include "runner.h"

#if NCNN_CUDA
namespace cuda_test {

std::string json_string(std::string_view text);
void print_header(Mode mode, bool details);
void print_summary(const Session& session);
void record_unavailable(Session& session, const char* reason, bool error = false);
void record_check(Session& session, const char* name, int result);
int record_case(Session& session, const std::string& parameters, int pack, const CaseOptions& options,
                const BackendResults& result);

} // namespace cuda_test
#endif // NCNN_CUDA
#endif // NCNN_CUDA_TEST_REPORT_H
