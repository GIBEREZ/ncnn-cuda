// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perf_CUDA_util.h"

#if NCNN_CUDA
#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <vector>

#define PERF_SUITE(id, name) int run_suite_##id();
#include "suites.inc"
#undef PERF_SUITE

namespace {
using layer_perf::PrecisionInfo;
using layer_perf::Status;
using layer_perf::Timing;

const std::filesystem::path log_root = std::filesystem::path(__FILE__).parent_path() / "log";

struct Suite
{
    const char* name;
    int (*run)();
};

const std::vector<Suite> suites = {
#define PERF_SUITE(id, name) {name, run_suite_##id},
#include "suites.inc"
#undef PERF_SUITE
};

struct CaseResult
{
    std::string layer, description;
    const PrecisionInfo& info;
    int input_pack;
    layer_perf::Precision precision;
    Timing cpu, cuda, vulkan, cuda_repeat;
};

// Each suite runs in its own process and inherits the parent's stdout.
struct WorkerOutput
{
    std::string_view suite;
    int row = 0;
    int failures = 0;
    bool details = false;
    std::ofstream progress;
};

WorkerOutput output;

bool select_suites(std::string_view names, std::vector<const Suite*>& selected)
{
    while (!names.empty())
    {
        size_t sep = names.find(';');
        auto name = names.substr(0, sep);
        size_t first = name.find_first_not_of(" \t");
        if (first == name.npos) return false;
        name = name.substr(first, name.find_last_not_of(" \t") - first + 1);
        auto it = std::find_if(suites.begin(), suites.end(), [name](const Suite& s) { return s.name == name; });
        if (it == suites.end())
        {
            const std::string local_name = "cuda." + std::string(name);
            it = std::find_if(suites.begin(), suites.end(), [&](const Suite& s) { return s.name == local_name; });
        }
        if (it == suites.end())
        {
            std::fprintf(stderr, "Unknown or disabled layer perf suite: %.*s\n", (int)name.size(), name.data());
            return false;
        }
        if (std::find(selected.begin(), selected.end(), &*it) == selected.end()) selected.push_back(&*it);
        if (sep == names.npos) break;
        names.remove_prefix(sep + 1);
    }
    return !selected.empty();
}

const char* status_name(Status status)
{
    if (status == Status::passed) return "PASS";
    if (status == Status::failed) return "FAIL";
    return "FALL";
}

std::string number(double value, bool speedup = false)
{
    char buf[64];
    std::snprintf(buf, sizeof(buf), speedup ? "%.2fx" : "%.6f", value);
    return buf;
}

void print_row(const char* number, const char* layer, const char* result, const char* storage, const char* operation,
               const char* accumulation, const char* cpu, const char* vulkan, const char* cuda, const char* speedup, const char* parameters)
{
    std::fprintf(stdout, "%6s  %-39s  %-6s  %-10s  %-9s  %-12s  %10s  %10s  %10s  %8s  %s\n",
                 number, layer, result, storage, operation, accumulation, cpu, vulkan, cuda, speedup, parameters);
}

std::string timing_value(Timing t)
{
    if (t.status == Status::passed) return number(t.ms);
    if (t.status == Status::unmeasured) return "-";
    return status_name(t.status);
}

void print_details(const CaseResult& c)
{
    const std::string label = c.layer + " pack" + std::to_string(c.input_pack) + " " + layer_perf::precision_name(c.precision);
    std::string parameters = c.description;
    parameters += " storage=" + c.info.storage;
    parameters += std::string(" operation=") + c.info.operation + " accumulation=" + c.info.accumulation;
    if (!c.info.model.empty()) parameters += " " + c.info.model;
    if (c.cpu.status == Status::failed || c.cpu.status == Status::skipped) parameters += " CPU: " + std::string(c.cpu.reason);
    if (c.cuda.reason) parameters += " CUDA: " + std::string(c.cuda.reason);
    if (c.vulkan.reason) parameters += " Vulkan: " + std::string(c.vulkan.reason);
    if (c.cuda_repeat.status == Status::failed) parameters += " CUDA repeat: " + std::string(c.cuda_repeat.reason);
    const bool paired = c.cuda_repeat.status == Status::passed && c.vulkan.status == Status::passed && c.cuda_repeat.ms > 0;
    const auto speed = paired ? number(c.vulkan.ms / c.cuda_repeat.ms, true) : "-";
    bool first = true;
    do
    {
        size_t width = std::min<size_t>(parameters.size(), 72);
        if (width < parameters.size())
        {
            const size_t space = parameters.rfind(' ', width);
            if (space != std::string::npos && space > 0) width = space;
        }
        std::fprintf(stdout, "%-38s %12s %12s %12s %12s %9s  %.*s\n", first ? label.c_str() : "",
                     first ? timing_value(c.cpu).c_str() : "", first ? timing_value(c.vulkan).c_str() : "",
                     first ? timing_value(c.cuda).c_str() : "", first ? timing_value(c.cuda_repeat).c_str() : "", first ? speed.c_str() : "",
                     (int)width, parameters.c_str());
        parameters.erase(0, width);
        parameters.erase(0, parameters.find_first_not_of(' '));
        first = false;
    } while (!parameters.empty());
}

int run_worker(const char* name, const char* directory, const char* start, bool details, const char* mask_text)
{
    const auto suite = std::find_if(suites.begin(), suites.end(), [name](const Suite& s) { return s.name == std::string_view(name); });
    int row = 0;
    const std::string_view first_row(start);
    const auto parsed = std::from_chars(start, start + first_row.size(), row);
    const std::filesystem::path dir_name(directory);
    if (suite == suites.end() || parsed.ec != std::errc{} || parsed.ptr != start + first_row.size() || row < 0 ||
        dir_name != dir_name.filename() || std::string_view(directory).substr(0, 16) != "ncnn-layer-perf-") return 2;
    const auto dir = log_root / dir_name;
    const auto log = dir / (std::string(name) + ".log");
#ifdef _WIN32
    if (!_wfreopen(log.c_str(), L"w", stderr)) return 2;
#else
    if (!std::freopen(log.c_str(), "w", stderr)) return 2;
#endif
    unsigned mask = 0;
    const auto mask_end = mask_text + std::char_traits<char>::length(mask_text);
    const auto bits = std::from_chars(mask_text, mask_end, mask);
    if (bits.ec != std::errc{} || bits.ptr != mask_end || !mask || mask > 15) return 2;
    // Quantization layers expose one fixed mixed-type operation under both selectors.
    const std::string_view key(name);
    if ((mask & 1u) && (key == "cuda.quantize" || key == "cuda.dequantize" || key == "cuda.requantize"))
        mask &= ~8u;
    output.suite = suite->name;
    output.row = row;
    output.details = details;
    output.progress.open(dir / (std::string(name) + ".rows"));
    if (!output.progress) return 1;

    int ret = 0;
    for (unsigned i = 0; i < 4; ++i)
        if (mask & (1u << i))
        {
            layer_perf::select_precision(static_cast<layer_perf::Precision>(i));
            if (suite->run() != 0) ret = 1;
        }
#if NCNN_VULKAN
    ncnn::destroy_gpu_instance();
#endif
    if (output.row == row) return 1;
    output.progress << "done\n";
    output.progress.close();
    return output.progress && output.failures == 0 ? ret : 1;
}

bool read_progress(const std::filesystem::path& path, int& row)
{
    std::ifstream progress(path);
    const int first = row;
    std::string entry;
    while (std::getline(progress, entry))
    {
        if (entry == "done") return row > first;
        if (entry != "row") break;
        ++row;
    }
    return false;
}

} // namespace

namespace layer_perf {
static bool selected_precisions[4] = {true, false, false, false};
static Precision precision = Precision::fp32;

const char* precision_name(Precision p)
{
    static const char* names[] = {"FP32", "FP16", "BF16", "INT8"};
    return names[static_cast<int>(p)];
}

Precision current_precision() { return precision; }
const bool* enabled_precisions() { return selected_precisions; }

void select_precision(Precision p)
{
    precision = p;
    for (int i = 0; i < 4; ++i) selected_precisions[i] = i == static_cast<int>(p);
}

int for_precisions(const bool enabled[4], void (*run_cases)())
{
    const bool requested[] = {enabled[0], enabled[1], enabled[2], enabled[3]};
    const Precision previous = precision;
    const int first = output.row;
    const int failures = output.failures;
    for (unsigned i = 0; i < 4; ++i)
    {
        if (!requested[i]) continue;
        select_precision(static_cast<Precision>(i));
        run_cases();
    }
    select_precision(previous);
    if (first == output.row) return 2;
    return output.failures == failures ? 0 : 1;
}

void record_case(const char* layer, const char* description, int input_pack, const PrecisionInfo& info,
                 Timing cpu, Timing cuda, Timing vulkan, Timing cuda_repeat)
{
    const bool failed = cpu.status == Status::failed || cuda.status == Status::failed || vulkan.status == Status::failed ||
                        cuda_repeat.status == Status::failed;
    const Timing measured = cuda_repeat.status == Status::unmeasured ? cuda : cuda_repeat;
    if (failed)
    {
        ++output.failures;
        std::fprintf(stderr, "%.*s %s  CPU=%s  CUDA=%s  Vulkan=%s\n", static_cast<int>(output.suite.size()), output.suite.data(),
                     description, cpu.reason ? cpu.reason : "PASS", measured.reason ? measured.reason : "PASS",
                     vulkan.reason ? vulkan.reason : "PASS");
    }

    // CPU or Vulkan failures do not change a validated CUDA precision.
    const bool cuda_ok = measured.status == Status::passed;
    const PrecisionInfo unverified{info.storage};
    const PrecisionInfo& reported = cuda_ok ? info : unverified;
    ++output.row;
    if (output.details)
    {
        print_details({layer, description, reported, input_pack, precision, cpu, cuda, vulkan, cuda_repeat});
    }
    else
    {
        std::string label(layer);
        if (output.suite.substr(0, 5) != "cuda." && output.suite.find('_') != std::string_view::npos)
            label += " (" + std::string(output.suite) + ")";
        if (vulkan.status == Status::skipped) label += " (Vulkan skipped)";
        std::string parameters(description);
        if (!reported.model.empty()) parameters += " " + reported.model;
        const bool vk_ok = vulkan.status == Status::passed;
        const bool paired = !failed && vk_ok && cuda_repeat.status == Status::passed && cuda_repeat.ms > 0;
        print_row(std::to_string(output.row).c_str(), label.c_str(), failed ? "FAIL" : cuda_ok ? "PASS" : "FALL",
                  reported.storage.c_str(), reported.operation, reported.accumulation,
                  timing_value(cpu).c_str(), timing_value(vulkan).c_str(),
                  timing_value(measured).c_str(), paired ? number(vulkan.ms / cuda_repeat.ms, true).c_str() : "-",
                  parameters.c_str());
    }
    std::fflush(stdout);
    // Preserve numbering even if a later case terminates the worker.
    output.progress << "row\n" << std::flush;
}
} // namespace layer_perf

int main(int argc, char** argv)
{
    if (argc == 7 && std::string_view(argv[1]) == "--worker")
        return run_worker(argv[2], argv[3], argv[4], std::string_view(argv[5]) == "1", argv[6]);
    std::vector<const Suite*> selected;
    bool details = false;
    unsigned precision_mask = 0, specified = 0;
    const auto usage = [&]() {
        std::fprintf(stderr, "Usage: %s [\"perfLayer=sigmoid;cast\"] [FP32=0|1] [FP16=0|1] [BF16=0|1] [INT8=0|1] [--details|--summary]\n", argv[0]);
        return 2;
    };
    for (int i = 1; i < argc; ++i)
    {
        std::string_view arg(argv[i]);
        if (arg == "--details") { details = true; continue; }
        if (arg == "--summary") { details = false; continue; }
        bool flag = false;
        for (unsigned bit = 0; bit < 4; ++bit)
        {
            const std::string name = std::string(layer_perf::precision_name(static_cast<layer_perf::Precision>(bit))) + "=";
            if (arg.substr(0, name.size()) != name) continue;
            const auto setting = arg.substr(name.size());
            if (specified & (1u << bit) || (setting != "0" && setting != "1")) return usage();
            specified |= 1u << bit;
            if (setting == "1") precision_mask |= 1u << bit;
            flag = true;
            break;
        }
        if (flag) continue;
        // Keep the selector used by existing CLion run configurations.
        if (selected.empty() && (arg.substr(0, 10) == "perfLayer=" || arg.substr(0, 10) == "testLayer=") &&
            select_suites(arg.substr(10), selected)) continue;
        return usage();
    }
    if (!specified) precision_mask = 1;
    if (!precision_mask) return usage();
    if (selected.empty())
        for (const auto& suite : suites) selected.push_back(&suite);
    if (selected.empty()) { std::fprintf(stderr, "No layer perf suites enabled.\n"); return 1; }

    std::error_code ec;
    std::filesystem::create_directories(log_root, ec);
    auto id = std::chrono::steady_clock::now().time_since_epoch().count();
    std::filesystem::path dir = log_root;
    while (!ec)
    {
        dir = log_root / ("ncnn-layer-perf-" + std::to_string(id++));
        if (std::filesystem::create_directory(dir, ec)) break;
    }
    if (ec)
    {
        std::fprintf(stderr, "Cannot create perf log directory %s: %s\n", dir.u8string().c_str(), ec.message().c_str());
        return 1;
    }
    const std::string rule(176, '-');
    if (details)
        std::fprintf(stdout, "%s\n%-38s %12s %12s %12s %12s %9s  %s\n%s\n", rule.c_str(), "CASE", "CPU AVG", "VULKAN AVG",
                     "CUDA FIRST", "CUDA FINAL", "SPEEDUP", "PARAMETERS", rule.c_str());
    else
        print_row("Number", "Layer", "Result", "Storage", "Operation", "Accumulation",
                  "CPU_Avg", "Vulkan_Avg", "Cuda_Avg", "Speedup", "Perf Parameters");
    std::vector<std::string> diagnostics;
    int row = 0;
    bool ok = true;
    std::fflush(stdout);
    for (const auto* suite : selected)
    {
        const auto code = layer_perf::run_suite_process(argv[0], suite->name, dir.filename().string(), row, details, precision_mask);
        const auto rows_file = dir / (std::string(suite->name) + ".rows");
        const bool complete = read_progress(rows_file, row);
        if (!complete && details)
        {
            ++row;
            std::fprintf(stdout, "%-38s %12s %12s %12s %12s %9s  Worker exited before reporting all cases.\n",
                         suite->name, "-", "-", "ERROR", "-", "-");
        }
        else if (!complete)
            print_row(std::to_string(++row).c_str(), suite->name, "ERROR", "-", "-", "-", "-", "-", "-", "-",
                      "Worker exited before reporting all cases.");
        std::filesystem::remove(rows_file, ec);
        if (code || !complete)
        {
            ok = false;
            diagnostics.push_back(std::string(suite->name) + " exited with code " + std::to_string(code) + ". See " +
                                  (dir / (std::string(suite->name) + ".log")).u8string());
        }
        else std::filesystem::remove(dir / (std::string(suite->name) + ".log"), ec);
        std::fflush(stdout);
    }
    if (details)
        std::fprintf(stdout, "%s\nTimes in ms. Speedup = Vulkan AVG / CUDA FINAL. CUDA FINAL repeats the same implementation. CPU AVG times the CPU reference.\n", rule.c_str());
    else std::fputs("Times in ms. Speedup = VulkanTime / CUDATime.\n", stdout);
    std::fputs("CUDA precision: Storage = input/output (requested if CUDA did not pass). Operation and Accumulation: N/A = not applicable, - = unverified.\n", stdout);
    std::fflush(stdout);
    for (const auto& message : diagnostics) std::fprintf(stderr, "%s\n", message.c_str());
    if (ok) std::filesystem::remove(dir, ec);
    return ok ? 0 : 1;
}
#endif // NCNN_CUDA
