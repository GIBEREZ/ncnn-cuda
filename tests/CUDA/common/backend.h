// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_TEST_BACKEND_H
#define NCNN_CUDA_TEST_BACKEND_H

#include "platform.h"

#if NCNN_CUDA
#include "layer.h"
#include <string>
#include <string_view>
#include <vector>

namespace cuda_test {

enum class Precision { fp32, fp16, bf16, int8 };

enum class Status { passed, skipped, failed, unmeasured };

struct Timing
{
    Status status;
    double ms;
    const char* reason;
    float max_abs_error = 0.f;
};

// Storage describes the activation types (requested types when CUDA did not run).
// Only a validated CUDA path supplies operation and accumulation. N/A means the
// path has no such computation; "-" means the precision was not established.
struct PrecisionInfo
{
    std::string storage;
    const char* operation = "-";
    const char* accumulation = "-";
    std::string model = {};
};

enum class Path { automatic, forward, inplace };

struct CaseOptions
{
    Precision precision;
    Path path = Path::automatic;
    bool shape_hint = false;
    bool benchmark = false;
};

// Evidence observed at the command boundary. A stream handle identifies
// the command used for one submission, not a permanent device identifier.
struct CudaExecution
{
    bool supports_inplace = false;
    bool inplace = false;
    std::string stream;
    std::vector<int> input_bits;
    std::vector<int> output_bits;
    std::vector<int> model_bits;
};

struct BackendResults
{
    PrecisionInfo info;
    Timing cpu, cuda, vulkan, cuda_repeat;
    bool same_device = false;
    std::string device_uuid;
    CudaExecution first, final;
};

const char* precision_name(Precision precision);
ncnn::Option fp32_options();
ncnn::Mat encode(const ncnn::Mat& input, Precision precision);
ncnn::Mat decode(const ncnn::Mat& input, Precision precision);
ncnn::Mat make_input(ncnn::Mat shape, float amplitude = 1.f, float offset = 0.f, unsigned phase = 0);
bool supports_cuda_case(std::string_view layer, Precision precision);

// Correctness runs execute once per backend. Benchmarks also validate the
// warm-up and final outputs, independently of any earlier correctness run.
BackendResults run_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& model,
                         const std::vector<ncnn::Mat>& inputs, int output_count, const CaseOptions& options);

} // namespace cuda_test
#endif // NCNN_CUDA
#endif // NCNN_CUDA_TEST_BACKEND_H
