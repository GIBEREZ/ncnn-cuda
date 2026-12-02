// SPDX-License-Identifier: BSD-3-Clause
#ifndef NCNN_BENCHNCNN_COMPARE_H
#define NCNN_BENCHNCNN_COMPARE_H
#include "benchmark_process.h"

static bool measure(const std::filesystem::path& exe, const char* backend, const char* model, int loops, int threads, double times[3])
{
    const std::string args = std::to_string(loops) + " " + std::to_string(threads) + " 0 0 0 backend=" + backend + " model=" + model;
    std::string output;
    if (!run_benchmark_process(exe, args, output))
        return false;
    std::string marker = std::string("NCNN_BENCH_RESULT\t") + backend + "\t";
    size_t pos = output.rfind(marker);
    return pos != std::string::npos &&
           sscanf(output.c_str() + pos + marker.size(), "%lf%lf%lf", times, times + 1, times + 2) == 3;
}

static bool compare_model(const char* name, int loops, int threads)
{
    wchar_t path[32768];
    DWORD length = GetModuleFileNameW(NULL, path, 32768);
    if (!length || length >= 32768)
        return false;
    const std::filesystem::path self(path);
    printf("%24s", name);
    bool success = true;
    for (const std::string& backend : {"cuda", "cpu", "vulkan"})
    {
        const auto exe = backend == "vulkan" ? self.parent_path() / "benchncnn_vulkan.exe" : self;
        double times[3];
        const bool ok = !strstr(name, "_int8") && measure(exe, backend.c_str(), name, loops, threads, times);
        success &= ok;
        for (int i = backend == "cuda" ? 0 : 2; i < 3; i++)
        {
            if (ok)
                printf(" %12.4f", times[i]);
            else
                printf(" %12s", "FAIL");
        }
    }
    puts("");
    fflush(stdout);
    return success;
}
#endif
