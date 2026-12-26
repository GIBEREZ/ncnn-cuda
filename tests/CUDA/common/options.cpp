// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "options.h"

#if NCNN_CUDA
#include "backend.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <string_view>

namespace cuda_test {

const char* precision_name(Precision p)
{
    static const char* names[] = {"FP32", "FP16", "BF16", "INT8"};
    return names[static_cast<int>(p)];
}

static bool parse_suites(std::string_view names, std::vector<std::string>& suites)
{
    for (;;)
    {
        const auto sep = names.find(';');
        auto name = names.substr(0, sep);
        const auto first = name.find_first_not_of(" \t");
        if (first == name.npos) return false;
        name = name.substr(first, name.find_last_not_of(" \t") - first + 1);
        if (std::find(suites.begin(), suites.end(), name) == suites.end())
            suites.emplace_back(name);
        if (sep == names.npos) return true;
        names.remove_prefix(sep + 1);
    }
}

static bool parse_seed(std::string_view text, unsigned& seed)
{
    if (text.empty()) return false;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, seed);
    return result.ec == std::errc{} && result.ptr == end;
}

int parse_options(int argc, char** argv, bool perf, RunOptions& opt)
{
    opt = RunOptions{};
    const auto usage = [&]() {
        std::fprintf(stderr, "Usage: %s [\"%sLayer=relu;gemm\"] [FP32=0|1] [FP16=0|1] [BF16=0|1] [INT8=0|1] [--details|--summary] [--strict] [--list] [--json[=FILE]] [--seed=N]\n",
                     argv[0], perf ? "perf" : "test");
        return 2;
    };

    bool have_seed = false;
    unsigned mask = 0, specified = 0;
    for (int i = 1; i < argc; ++i)
    {
        const std::string_view arg(argv[i]);
        if (arg == "--details") { opt.details = true; continue; }
        if (arg == "--summary") { opt.details = false; continue; }
        if (arg == "--strict") { opt.strict = true; continue; }
        if (arg == "--list") { opt.list = true; continue; }

        if (arg == "--seed" || arg.substr(0, 7) == "--seed=")
        {
            if (have_seed || (arg == "--seed" && i + 1 == argc)) return usage();
            const std::string_view value = arg == "--seed" ? argv[++i] : arg.substr(7);
            if (!parse_seed(value, opt.seed)) return usage();
            have_seed = true;
            continue;
        }
        if (arg == "--json" || arg.substr(0, 7) == "--json=")
        {
            if (!opt.json.empty()) return usage();
            if (arg == "--json")
            {
                opt.json = perf ? "perf_cuda.json" : "test_cuda.json";
                if (i + 1 < argc && argv[i + 1][0] != '-' && std::string_view(argv[i + 1]).find('=') == arg.npos)
                    opt.json = argv[++i];
            }
            else opt.json = arg.substr(7);
            if (opt.json.empty()) return usage();
            continue;
        }

        const auto sep = arg.find('=');
        if (sep == arg.npos) return usage();
        const auto key = arg.substr(0, sep);
        const auto value = arg.substr(sep + 1);
        // Existing CLion configurations also use testLayer for perf.
        if (key == "testLayer" || (perf && key == "perfLayer"))
        {
            if (!opt.suites.empty() || !parse_suites(value, opt.suites)) return usage();
            continue;
        }

        unsigned bit = 0;
        while (bit < 4 && key != precision_name(static_cast<Precision>(bit))) ++bit;
        if (bit == 4 || (specified & (1u << bit)) || (value != "0" && value != "1")) return usage();
        specified |= 1u << bit;
        if (value == "1") mask |= 1u << bit;
    }
    if (specified) opt.mask = mask;
    return opt.mask ? 0 : usage();
}

} // namespace cuda_test
#endif // NCNN_CUDA
