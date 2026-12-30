// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "runner.h"

#if NCNN_CUDA
#include "report.h"

#if NCNN_VULKAN
#include "gpu.h"
#endif

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>

namespace cuda_test {
namespace {

namespace fs = std::filesystem;
const fs::path log_root = fs::path(__FILE__).parent_path().parent_path() / "log";

const Suite* find_suite(const std::vector<Suite>& suites, std::string_view name)
{
    for (const Suite& suite : suites)
        if (name == suite.name) return &suite;
    return nullptr;
}

bool select_suites(const std::vector<Suite>& suites, const RunOptions& options, Mode mode, std::vector<const Suite*>& selected)
{
    if (options.suites.empty())
        for (const Suite& suite : suites) selected.push_back(&suite);

    for (const std::string& name : options.suites)
    {
        const Suite* suite = find_suite(suites, name);
        if (!suite && mode == Mode::perf) suite = find_suite(suites, "cuda." + name);
        if (!suite && mode == Mode::test && name.substr(0, 5) == "cuda.") suite = find_suite(suites, name.substr(5));
        if (!suite)
        {
            std::fprintf(stderr, "Unknown or disabled suite: %s\n", name.c_str());
            return false;
        }
        if (std::find(selected.begin(), selected.end(), suite) == selected.end())
            selected.push_back(suite);
    }
    return !selected.empty();
}

bool registered(const char* layer)
{
    std::unique_ptr<ncnn::Layer> op(ncnn::create_layer_cuda(layer));
    return op != nullptr;
}

void list_suite(const Suite& suite, std::ostream& json)
{
    const bool available = registered(suite.layer);
    std::printf("%-29s %-26s", suite.name, available ? "CUDA registered" : "CUDA missing");
    json << "{\"suite\":" << json_string(suite.name) << ",\"layer\":" << json_string(suite.layer)
         << ",\"registered\":" << std::boolalpha << available << ",\"candidate_precisions\":[";
    bool first = true;
    for (Precision p : {Precision::fp32, Precision::fp16, Precision::bf16, Precision::int8})
    {
        if (!supports_cuda_case(suite.layer, p)) continue;
        std::printf(" %s", precision_name(p));
        if (!first) json << ',';
        json << json_string(precision_name(p));
        first = false;
    }
    std::putchar('\n');
    json << "]}";
}

bool parse_number(std::string_view value, unsigned& n)
{
    const auto end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, n);
    return parsed.ec == std::errc{} && parsed.ptr == end;
}

bool redirect_log(const fs::path& log)
{
#if defined(_MSC_VER)
    FILE* redirected = nullptr;
    return _wfreopen_s(&redirected, log.c_str(), L"w", stderr) == 0;
#elif defined(_WIN32)
    return _wfreopen(log.c_str(), L"w", stderr) != nullptr;
#else
    return std::freopen(log.c_str(), "w", stderr) != nullptr;
#endif
}

// The parent accepts a suite only after the worker has closed its report.
// A crash, a missing completion marker and an empty run are distinct failures.
int worker(char** argv, Mode mode, const std::vector<Suite>& suites)
{
    const Suite* suite = find_suite(suites, argv[2]);
    const std::string folder = argv[3];
    RunOptions options;
    unsigned flags = 0;
    if (!suite || folder.substr(0, 9) != "ncnn-run-" || folder.size() == 9 ||
        folder.find_first_not_of("0123456789", 9) != std::string::npos ||
        !parse_number(argv[4], options.seed) || !parse_number(argv[5], flags) || flags > 3 ||
        !parse_number(argv[6], options.mask) || options.mask == 0 || options.mask > 15)
        return 2;

    options.details = (flags & 1) != 0;
    options.strict = (flags & 2) != 0;
    const fs::path dir = log_root / folder;
    const std::string name = suite->name;
    if (!redirect_log(dir / (name + ".log"))) return 2;
    std::ofstream rows(dir / (name + ".rows"));
    if (!rows) return 2;

    const bool available = registered(suite->layer);
    int passed = 0;
    int failures = 0;
    for (unsigned i = 0; i < 4; ++i)
    {
        if (!(options.mask & (1u << i))) continue;
        Session s{*suite, options, mode, static_cast<Precision>(i), rows};
        if (!supports_cuda_case(suite->layer, s.precision))
            record_unavailable(s, "unsupported CUDA precision");
        else if (!available)
            record_unavailable(s, "no CUDA registration in this build", true);
        else
        {
            const int rc = run_cases(s);
            if (rc && !s.failed) record_unavailable(s, "suite returned an error", true);
            if (!s.passed && !s.failed && !s.skipped) record_unavailable(s, "empty suite", true);
            if (mode == Mode::test) print_summary(s);
        }
        passed += s.passed;
        failures += s.failed;
        rows.flush();
        std::fflush(stdout);
    }
#if NCNN_VULKAN
    ncnn::destroy_gpu_instance();
#endif
    rows << "done\n";
    rows.close();
    return !rows || failures || !passed ? 1 : 0;
}

struct Results
{
    std::ostringstream data;
    bool first = true;

    std::ostream& next()
    {
        if (!first) data << ",\n";
        first = false;
        return data;
    }

    bool collect(const fs::path& path)
    {
        std::ifstream stream(path);
        std::string line;
        bool have_result = false;
        while (std::getline(stream, line))
        {
            if (line == "done") return have_result;
            if (line.empty() || line.front() != '{' || line.back() != '}') return false;
            next() << line;
            have_result = true;
        }
        return false;
    }

    bool save(Mode mode, const RunOptions& opt, bool success) const
    {
        if (opt.json.empty()) return true;
        std::ofstream file(fs::u8path(opt.json), std::ios::binary);
        file << "{\"schema\":1,\"mode\":\"" << (mode == Mode::test ? "test" : "perf")
             << "\",\"seed\":" << opt.seed << ",\"strict\":" << std::boolalpha << opt.strict
             << ",\"list\":" << opt.list << ",\"success\":" << success
             << ",\"results\":[\n" << data.str() << "\n]}\n";
        file.close();
        if (!file) std::fprintf(stderr, "Cannot write JSON report: %s\n", opt.json.c_str());
        return !!file;
    }
};

bool execute(const char* executable, Mode mode, const RunOptions& opt, const std::vector<const Suite*>& suites, Results& results)
{
    std::error_code error;
    fs::create_directories(log_root, error);
    auto id = static_cast<unsigned long long>(std::chrono::steady_clock::now().time_since_epoch().count());
    fs::path dir;
    while (!error)
    {
        dir = log_root / ("ncnn-run-" + std::to_string(id++));
        if (fs::create_directory(dir, error)) break;
    }
    if (error)
    {
        std::fprintf(stderr, "Cannot create log directory: %s\n", error.message().c_str());
        return false;
    }

    print_header(mode, opt.details);
    bool ok = true;
    for (const Suite* suite : suites)
    {
        std::fflush(stdout);
        const auto code = run_suite_process(executable, suite->name, dir.filename().string(), opt);
        const std::string name = suite->name;
        const fs::path rows = dir / (name + ".rows");
        const fs::path log = dir / (name + ".log");
        const bool complete = results.collect(rows);
        if (!complete)
        {
            results.next() << "{\"suite\":" << json_string(name)
                           << ",\"kind\":\"worker\",\"status\":\"ERROR\",\"exit_code\":" << code << '}';
            std::fprintf(stderr, "%s ERROR: incomplete worker report\n", suite->name);
        }
        if (code != 0 || !complete)
        {
            ok = false;
            std::fprintf(stderr, "%s exited with code %lld. See %s\n", suite->name, code, log.u8string().c_str());
        }
        else fs::remove(log, error);
        fs::remove(rows, error);
    }
    if (ok) fs::remove(dir, error);
    if (mode == Mode::perf)
        std::puts("Times in us. Speedup = VULKAN AVG / CUDA FINAL. CUDA FIRST and FINAL repeat the same implementation.");
    return ok;
}

} // namespace

int run_suites(int argc, char** argv, Mode mode, const std::vector<Suite>& suites)
{
    if (argc == 7 && std::string_view(argv[1]) == "--worker") return worker(argv, mode, suites);
    RunOptions options;
    if (parse_options(argc, argv, mode == Mode::perf, options) != 0) return 2;
    std::vector<const Suite*> selected;
    if (!select_suites(suites, options, mode, selected)) return 2;

    Results results;
    bool ok = true;
    if (options.list)
    {
        std::printf("%-29s %-26s %s\n", "SUITE", "BUILD", "CANDIDATE PRECISIONS");
        for (const Suite* suite : selected) list_suite(*suite, results.next());
    }
    else ok = execute(argv[0], mode, options, selected, results);
    return results.save(mode, options, ok) && ok ? 0 : 1;
}

} // namespace cuda_test
#endif // NCNN_CUDA
