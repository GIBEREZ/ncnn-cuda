// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "report.h"

#include <algorithm>
#include <cstdarg>
#include <cstdio>
#include <initializer_list>
#include <random>

namespace cuda_test {
namespace {

// A suite runs synchronously inside one worker. Its input sequence must not
// depend on which other operators or precisions the caller selected.
thread_local Session* active = nullptr;
thread_local std::mt19937 random_engine;

ncnn::Mat random_mat(ncnn::Mat m)
{
    if (m.empty()) return m;
    for (int q = 0; q < m.c; ++q)
    {
        float* data = m.channel(q);
        for (int i = 0; i < m.w * m.h * m.d; ++i)
            data[i] = (int(random_engine() % 8193u) - 4096) / 2048.f;
    }
    return m;
}

ncnn::Mat int_array(std::initializer_list<int> values)
{
    ncnn::Mat m(static_cast<int>(values.size()));
    if (!m.empty()) std::copy(values.begin(), values.end(), static_cast<int*>(m.data));
    return m;
}

std::string describe(const std::vector<ncnn::Mat>& inputs, const char* format, va_list args)
{
    std::string label;
    for (const auto& m : inputs)
    {
        if (!label.empty()) label += ",";
        if (m.empty())
        {
            label += "[]";
            continue;
        }
        label += "[" + std::to_string(m.w);
        if (m.dims >= 2) label += "x" + std::to_string(m.h);
        if (m.dims == 4) label += "x" + std::to_string(m.d);
        if (m.dims >= 3) label += "x" + std::to_string(m.c);
        label += "]";
    }
    if (format && *format)
    {
        char buffer[512];
        const int length = std::vsnprintf(buffer, sizeof(buffer), format, args);
        if (!label.empty()) label += " ";
        label += length >= 0 ? buffer : "invalid case description";
    }
    return label;
}

int execute(Mode mode, const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
            const std::vector<ncnn::Mat>& inputs, int outputs, const char* format, va_list args)
{
    Session& session = *active;
    if (mode != session.mode || std::string_view(layer) != session.suite.layer)
    {
        record_unavailable(session, "case does not match the registered layer or mode", true);
        return 1;
    }

    const std::string label = describe(inputs, format, args);
    const int pack = inputs.empty() ? 1 : inputs[0].elempack;
    std::fprintf(stderr, "%s %s %s\n", layer, precision_name(session.precision), label.c_str());
    std::fflush(stderr);

    bool inplace = false;
    auto submit = [&](Path path, bool hint) {
        const CaseOptions options{session.precision, path, hint, mode == Mode::perf};
        const BackendResults result = run_layer(layer, pd, weights, inputs, outputs, options);
        inplace = inplace || result.first.supports_inplace;
        return record_case(session, label, pack, options, result);
    };

    if (mode == Mode::perf)
        return submit(Path::automatic, false);

    // The public forward path and the in-place path must both work. The
    // backend prepares a fresh pipeline and independent inputs for each.
    if (submit(Path::forward, false) || submit(Path::forward, true)) return 1;
    if (!inplace || inputs.empty() || inputs.size() != static_cast<size_t>(outputs)) return 0;
    return submit(Path::inplace, false) || submit(Path::inplace, true);
}

} // namespace

ncnn::Mat RandomMat(int w) { return random_mat(ncnn::Mat(w)); }
ncnn::Mat RandomMat(int w, int h) { return random_mat(ncnn::Mat(w, h)); }
ncnn::Mat RandomMat(int w, int h, int c) { return random_mat(ncnn::Mat(w, h, c)); }
ncnn::Mat RandomMat(int w, int h, int d, int c) { return random_mat(ncnn::Mat(w, h, d, c)); }
ncnn::Mat IntArray(int a) { return int_array({a}); }
ncnn::Mat IntArray(int a, int b) { return int_array({a, b}); }
ncnn::Mat IntArray(int a, int b, int c) { return int_array({a, b, c}); }
ncnn::Mat IntArray(int a, int b, int c, int d) { return int_array({a, b, c, d}); }

Precision current_precision()
{
    return active->precision;
}

bool int8_enabled()
{
    return NCNN_INT8 != 0;
}

std::vector<ncnn::Mat> make_linear_weights(int count, int outputs, int scale_count)
{
    const ncnn::Mat bias = make_input(ncnn::Mat(outputs), 0.03125f, 0.f, 31);
    if (current_precision() != Precision::int8)
        return {make_input(ncnn::Mat(count), 0.03125f), bias};

    ncnn::Mat filter(count, static_cast<size_t>(1));
    signed char* data = filter;
    for (int i = 0; i < count; ++i)
        data[i] = static_cast<signed char>((i * 11 + 3) % 31 - 15);
    ncnn::Mat scales(scale_count), input_scale(1);
    scales.fill(128.f);
    input_scale[0] = 32.f;
    return {filter, bias, scales, input_scale};
}

int run_cases(Session& session)
{
    random_engine.seed(session.options.seed);
    active = &session;
    const int result = session.suite.run();
    active = nullptr;
    return result;
}

int test_check(const char* name, int (*check)(Precision))
{
    if (!active->passed || active->failed) return active->failed ? 1 : 0;
    const int result = check(active->precision);
    record_check(*active, name, result);
    return result;
}

int test_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
               const ncnn::Mat& input, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    const int ret = execute(Mode::test, layer, pd, weights, {input}, 1, format, args);
    va_end(args);
    return ret;
}

int test_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
               const std::vector<ncnn::Mat>& inputs, int outputs, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    const int ret = execute(Mode::test, layer, pd, weights, inputs, outputs, format, args);
    va_end(args);
    return ret;
}

void perf_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                const ncnn::Mat& input, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    execute(Mode::perf, layer, pd, weights, {input}, 1, format, args);
    va_end(args);
}

void perf_layer(const char* layer, const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                const std::vector<ncnn::Mat>& inputs, int outputs, const char* format, ...)
{
    va_list args;
    va_start(args, format);
    execute(Mode::perf, layer, pd, weights, inputs, outputs, format, args);
    va_end(args);
}

} // namespace cuda_test
#endif // NCNN_CUDA
