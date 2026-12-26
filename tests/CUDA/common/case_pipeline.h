// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_CUDA_TEST_PIPELINE_H
#define NCNN_CUDA_TEST_PIPELINE_H

#include "layer_case.h"

#if NCNN_CUDA
#include "modelbin.h"
#include <memory>

namespace cuda_test {

constexpr int repeats = 30;

struct Pipeline
{
    std::unique_ptr<ncnn::Layer> op;
    ncnn::Option opt;
    bool created = false;

    bool prepare(const std::vector<ncnn::Mat>& weights)
    {
        if (op->load_model(ncnn::ModelBinFromMatArray(weights.data())) != 0) return false;
        created = op->create_pipeline(opt) == 0;
        return created;
    }

    ~Pipeline() { if (created) op->destroy_pipeline(opt); }
};

inline Timing fail(const char* reason) { return {Status::failed, 0, reason}; }
inline Timing skip(const char* reason) { return {Status::skipped, 0, reason}; }
inline Timing unmeasured(const char* reason = "not measured") { return {Status::unmeasured, 0, reason}; }

size_t populated_inputs(std::string_view layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& inputs);
bool use_inplace(const LayerCase& c, const ncnn::Layer& op);
void apply_shape_hint(const LayerCase& c, ncnn::Layer& op);

Timing measure_cuda(const LayerCase& c, PrecisionInfo& info, CudaExecution& execution);
#if NCNN_VULKAN
Timing measure_vk(const LayerCase& c, const char* cuda_uuid, bool& same_device);
#endif

} // namespace cuda_test
#endif // NCNN_CUDA
#endif // NCNN_CUDA_TEST_PIPELINE_H
