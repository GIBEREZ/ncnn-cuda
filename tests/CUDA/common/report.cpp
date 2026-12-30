// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "report.h"

#if NCNN_CUDA
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <iomanip>
#include <ostream>

#ifdef _WIN32
#include <windows.h>
#endif

namespace cuda_test {

std::string json_string(std::string_view text)
{
    std::string out = "\"";
    for (unsigned char c : text)
    {
        if (c == '"' || c == '\\') out += '\\';
        if (c < 0x20)
        {
            const char hex[] = "0123456789abcdef";
            out += "\\u00";
            out += hex[c >> 4];
            out += hex[c & 15];
        }
        else out += static_cast<char>(c);
    }
    return out + '"';
}

namespace {

const char* status_name(Status status)
{
    switch (status)
    {
    case Status::passed: return "PASS";
    case Status::skipped: return "FALL";
    case Status::failed: return "FAIL";
    default: return "-";
    }
}

std::string microseconds(const Timing& t)
{
    if (t.status != Status::passed) return status_name(t.status);
    char text[64];
    std::snprintf(text, sizeof(text), "%.2f", t.ms * 1000.0);
    return text;
}

std::string speedup_symbol()
{
#ifdef _WIN32
    // Only a console needs its active code page. Redirected logs stay UTF-8.
    DWORD mode;
    if (GetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), &mode))
    {
        char symbol[4];
        const int size = WideCharToMultiByte(GetConsoleOutputCP(), 0, L"×", 1, symbol, sizeof(symbol), nullptr, nullptr);
        if (size > 0) return std::string(symbol, size);
    }
#endif
    return "×";
}

void write_backend(std::ostream& out, const Timing& t, bool timed)
{
    out << "{\"status\":" << json_string(status_name(t.status)) << ",\"ms\":";
    if (timed && t.status == Status::passed && std::isfinite(t.ms)) out << t.ms;
    else out << "null";
    out << ",\"reason\":" << json_string(t.reason ? t.reason : "") << '}';
}

void write_bits(std::ostream& out, const std::vector<int>& widths)
{
    out << '[';
    for (size_t i = 0; i < widths.size(); ++i)
    {
        if (i) out << ',';
        out << widths[i];
    }
    out << ']';
}

void write_execution(std::ostream& out, const CudaExecution& run)
{
    if (run.stream.empty())
    {
        out << "null";
        return;
    }
    out << "{\"command_stream\":" << json_string(run.stream)
        << ",\"path\":" << json_string(run.inplace ? "inplace" : "forward") << ",\"input_bits\":";
    write_bits(out, run.input_bits);
    out << ",\"output_bits\":";
    write_bits(out, run.output_bits);
    out << ",\"host_weight_bits\":";
    write_bits(out, run.model_bits);
    out << '}';
}

std::ostream& start_record(Session& session, const char* kind, const char* status)
{
    return session.results << std::setprecision(12)
        << "{\"suite\":" << json_string(session.suite.name)
        << ",\"layer\":" << json_string(session.suite.layer)
        << ",\"precision\":" << json_string(precision_name(session.precision))
        << ",\"kind\":" << json_string(kind)
        << ",\"status\":" << json_string(status);
}

bool failed(const BackendResults& r)
{
    return r.cpu.status == Status::failed || r.cuda.status == Status::failed ||
           r.vulkan.status == Status::failed || r.cuda_repeat.status == Status::failed;
}

std::string diagnostics(const BackendResults& r)
{
    std::string text;
    auto append = [&](const char* backend, const Timing& t) {
        if (t.reason && t.status != Status::unmeasured)
            text += std::string(" ") + backend + "=" + t.reason;
    };
    append("CPU", r.cpu);
    append("CUDA", r.cuda);
    append("Vulkan", r.vulkan);
    append("CUDA_FINAL", r.cuda_repeat);
    return text;
}

} // namespace

void print_header(Mode mode, bool details)
{
    if (mode == Mode::perf && details)
        std::printf("%-36s %12s %12s %12s %12s %10s  %s\n",
                    "CASE", "CPU AVG", "VULKAN AVG", "CUDA FIRST", "CUDA FINAL", "SPEEDUP", "PARAMETERS");
    else if (mode == Mode::perf)
        std::printf("%-30s %-6s %-15s %-12s %-13s %12s %12s %12s %10s  %s\n",
                    "SUITE", "RESULT", "STORAGE", "OPERATION", "ACCUMULATION", "CPU AVG", "VULKAN AVG", "CUDA FINAL", "SPEEDUP", "PARAMETERS");
}

void print_summary(const Session& s)
{
    const char* status = s.failed ? "FAIL" : !s.passed ? "FALL" : s.skipped ? "PARTIAL" : "PASS";
    std::printf("%s %s %s CPU/CUDA=%d Vulkan=%d same_gpu=%d failed=%d skipped=%d max_abs=%.9g",
                s.suite.name, precision_name(s.precision), status, s.passed, s.vulkan, s.paired,
                s.failed, s.skipped, s.max_abs_error);
    for (const auto& path : s.paths) std::printf(" [%s]", path.c_str());
    std::putchar('\n');
}

void record_unavailable(Session& s, const char* reason, bool error)
{
    const bool failure = error || s.options.strict;
    if (failure) ++s.failed;
    else ++s.skipped;
    const char* status = failure ? "FAIL" : "FALL";
    std::printf("%s %s %s %s\n", s.suite.name, precision_name(s.precision), status, reason);
    start_record(s, "suite", status) << ",\"reason\":" << json_string(reason) << "}\n";
}

void record_check(Session& s, const char* name, int result)
{
    const char* status = result ? "FAIL" : "PASS";
    if (result) ++s.failed;
    std::printf("%s %s %s %s\n", s.suite.name, precision_name(s.precision), name, status);
    start_record(s, "check", status) << ",\"check\":" << json_string(name) << "}\n";
}

int record_case(Session& s, const std::string& parameters, int pack, const CaseOptions& opts, const BackendResults& r)
{
    const bool timed = opts.benchmark;
    const bool vk = r.vulkan.status == Status::passed;
    const bool executed = r.cuda.status == Status::passed;
    const bool verified = executed && !r.first.stream.empty() && r.info.storage.find('-') == std::string::npos && std::string_view(r.info.operation) != "-" &&
                          std::string_view(r.info.accumulation) != "-";
    const bool paired = verified && !failed(r) && vk && r.same_device &&
                        (!timed || (r.cuda_repeat.status == Status::passed && r.cuda_repeat.ms > 0 && r.vulkan.ms > 0));
    const bool faster = timed && paired && r.cuda_repeat.ms < r.vulkan.ms;
    const bool invalid = failed(r) || (executed && !verified);
    // The FP32 oracle is mandatory. A separate native CPU timing may be
    // unavailable for low precision, even with a validated device pair.
    const bool failure = invalid || (s.options.strict && (!paired || (timed && !faster)));
    const bool skipped = !verified || (timed && !paired);
    const char* status = failure ? "FAIL" : skipped ? "FALL" : "PASS";
    if (failure) ++s.failed;
    else if (skipped) ++s.skipped;
    else ++s.passed;
    if (vk) ++s.vulkan;
    if (paired) ++s.paired;
    if (verified)
    {
        s.max_abs_error = std::max(s.max_abs_error, r.cuda.max_abs_error);
        const std::string signature = r.info.storage + "/" + r.info.operation + "/" + r.info.accumulation;
        if (std::find(s.paths.begin(), s.paths.end(), signature) == s.paths.end()) s.paths.push_back(signature);
    }

    std::string reason = diagnostics(r);
    if (executed && !verified) reason += " CUDA precision not established";
    if (vk && executed && !r.same_device) reason += " no matching device UUID";
    if (s.options.strict && !paired && reason.empty()) reason = " missing validated same-GPU pair";
    if (s.options.strict && timed && paired && !faster) reason += " CUDA FINAL >= VULKAN AVG";

    const char* path = opts.path == Path::inplace || r.first.inplace ? "inplace" : "forward";
    const std::string label = std::string(s.suite.name) + " " + precision_name(s.precision);
    const char* op = verified ? r.info.operation : "-";
    const char* acc = verified ? r.info.accumulation : "-";
    if (timed)
    {
        static const std::string symbol = speedup_symbol();
        char speedup[64] = "-";
        // Pad the number separately so the multibyte suffix occupies one column.
        if (paired)
            std::snprintf(speedup, sizeof(speedup), "%9.3f%s", r.vulkan.ms / r.cuda_repeat.ms, symbol.c_str());

        const std::string params = parameters + " pack=" + std::to_string(pack) + " " + r.info.model + reason;
        if (s.options.details)
            std::printf("%-36s %12s %12s %12s %12s %10s  %s %s storage=%s op=%s acc=%s\n", label.c_str(),
                        microseconds(r.cpu).c_str(), microseconds(r.vulkan).c_str(), microseconds(r.cuda).c_str(),
                        microseconds(r.cuda_repeat).c_str(), speedup, status, params.c_str(), r.info.storage.c_str(), op, acc);
        else
            std::printf("%-30s %-6s %-15s %-12s %-13s %12s %12s %12s %10s  %s\n",
                        label.c_str(), status, r.info.storage.c_str(), op, acc, microseconds(r.cpu).c_str(),
                        microseconds(r.vulkan).c_str(), microseconds(r.cuda_repeat).c_str(), speedup, params.c_str());
    }
    else if (s.options.details || failure || skipped)
        std::printf("%s %s %s hint=%d %s CPU=%s CUDA=%s Vulkan=%s same_gpu=%d storage=%s op=%s acc=%s max_abs=%.9g%s\n",
                    label.c_str(), status, path, opts.shape_hint, parameters.c_str(), status_name(r.cpu.status),
                    status_name(r.cuda.status), status_name(r.vulkan.status), r.same_device, r.info.storage.c_str(), op, acc,
                    r.cuda.max_abs_error, reason.c_str());

    if (failure) std::fprintf(stderr, "%s %s hint=%d %s%s\n", label.c_str(), path, opts.shape_hint, parameters.c_str(), reason.c_str());
    std::ostream& out = start_record(s, "case", status);
    out << ",\"parameters\":" << json_string(parameters)
        << ",\"pack\":" << pack << ",\"path\":" << json_string(path)
        << ",\"shape_hint\":" << std::boolalpha << opts.shape_hint
        << ",\"requested_storage\":" << json_string(r.info.storage)
        << ",\"precision_verified\":" << verified
        << ",\"storage\":" << json_string(verified ? r.info.storage : "-")
        << ",\"operation\":" << json_string(op) << ",\"accumulation\":" << json_string(acc)
        << ",\"model\":" << json_string(r.info.model)
        << ",\"same_gpu\":" << r.same_device << ",\"paired\":" << paired
        << ",\"max_abs_error\":";
    if (verified && std::isfinite(r.cuda.max_abs_error)) out << r.cuda.max_abs_error;
    else out << "null";
    out << ",\"cpu\":";
    write_backend(out, r.cpu, timed);
    out << ",\"vulkan\":";
    write_backend(out, r.vulkan, timed);
    out << ",\"cuda\":";
    write_backend(out, r.cuda, timed);
    out << ",\"cuda_final\":";
    write_backend(out, r.cuda_repeat, timed);
    out << ",\"device_uuid\":" << json_string(r.device_uuid);
    out << ",\"first_execution\":";
    write_execution(out, r.first);
    out << ",\"final_execution\":";
    write_execution(out, r.final);
    out << ",\"speedup\":";
    if (timed && paired) out << r.vulkan.ms / r.cuda_repeat.ms;
    else out << "null";
    out << ",\"reason\":" << json_string(reason) << "}\n";
    return failure ? 1 : 0;
}

} // namespace cuda_test
#endif // NCNN_CUDA
