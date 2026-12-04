// SPDX-License-Identifier: BSD-3-Clause

#include "benchmark_process.h"
#include "perfutil.h"

#include <cmath>
#include <cstdlib>
#include <map>
#include <sstream>
#include <vector>

struct PerfCase
{
    const char* layer;
    int (*run)();
};

#include "perf_all_registry.h"

static int run_unary_case(const char* layer)
{
    perf_layer(layer, ncnn::ParamDict(), std::vector<ncnn::Mat>(), PerfMat(56, 56, 64), NULL);
    return 0;
}

static PerfCase find_case(const char* layer)
{
    for (const PerfCase& entry : cases)
    {
        if (entry.layer && strcmp(entry.layer, layer) == 0)
            return entry;
    }

    // These operators accept a single tensor and their default parameters.
    const char* unary[] = {"AbsVal", "BNLL", "CELU", "Clip", "ELU", "Erf", "Exp", "GELU",
                           "HardSigmoid", "HardSwish", "Log", "Mish", "SELU", "Swish", "TanH"};
    for (const char* name : unary)
    {
        if (strcmp(name, layer) == 0)
            return {name, nullptr};
    }
    return {nullptr, nullptr};
}

static int run_cases(const char* layer, const char* backend)
{
    const PerfCase entry = find_case(layer);
    if (!entry.layer)
        return 0;
    perf_set_backend(backend);
    return entry.run ? entry.run() : run_unary_case(entry.layer);
}

struct PerfRow
{
    double times[3] = {-1., -1., -1.};
};

static void print_row(const char* label, const char* cpu, const char* vulkan, const char* cuda, const char* parameters = "")
{
    printf("%-56s %12s %12s %12s%s%s\n", label, cpu, vulkan, cuda, parameters[0] ? "  " : "", parameters);
}

static void compare_layer(const std::filesystem::path& self, const char* layer)
{
    if (!find_case(layer).layer)
    {
        print_row(layer, "None", "None", "None");
        return;
    }

    const char* backends[] = {"cpu", "vulkan", "cuda"};
    std::vector<std::string> order;
    std::map<std::string, PerfRow> rows;
    for (int i = 0; i < 3; i++)
    {
        const auto worker = i == 1 ? self.parent_path() / "perf_all_vulkan.exe" : self;
        const std::string args = std::string("--worker ") + backends[i] + " " + layer;
        std::string output;
        if (!run_benchmark_process(worker, args, output))
            continue;

        std::istringstream lines(output);
        std::string line;
        const std::string marker = "NCNN_PERF\t";
        std::map<std::string, int> occurrences;
        while (std::getline(lines, line))
        {
            if (line.compare(0, marker.size(), marker) != 0)
                continue;
            const size_t separator = line.find('\t', marker.size());
            if (separator == std::string::npos)
                continue;
            const std::string tag = line.substr(marker.size(), separator - marker.size());
            const int occurrence = occurrences[tag]++;
            const std::string key = occurrence ? tag + " #" + std::to_string(occurrence + 1) : tag;
            if (rows.emplace(key, PerfRow()).second)
                order.push_back(key);

            const char* value = line.c_str() + separator + 1;
            char* end = nullptr;
            const double time = strtod(value, &end);
            if (value != end && (*end == '\0' || *end == '\r') && std::isfinite(time) && time >= 0.)
                rows[key].times[i] = time;
        }
    }

    if (rows.empty())
    {
        order.emplace_back();
        rows.emplace("", PerfRow());
    }
    for (const std::string& tag : order)
    {
        // Worker tags contain comma-separated shapes followed by padded parameters.
        const size_t shape_end = tag.find(' ');
        const std::string shape = tag.substr(0, shape_end);
        const std::string label = shape.empty() ? layer : std::string(layer) + " " + shape;
        const size_t parameters_start = tag.find_first_not_of(' ', shape_end);
        const char* parameters = parameters_start == std::string::npos ? "" : tag.c_str() + parameters_start;

        const PerfRow& row = rows.at(tag);
        const char* timings[] = {"FAIL", "FAIL", "FAIL"};
        char values[3][32];
        for (int i = 0; i < 3; i++)
        {
            if (row.times[i] >= 0.)
            {
                snprintf(values[i], sizeof(values[i]), "%.6f", row.times[i]);
                timings[i] = values[i];
            }
        }
        print_row(label.c_str(), timings[0], timings[1], timings[2], parameters);
    }
    fflush(stdout);
}

int main(int argc, char** argv)
{
    if (argc == 4 && strcmp(argv[1], "--worker") == 0)
        return run_cases(argv[3], argv[2]);
    if (argc > 2)
    {
        fprintf(stderr, "Usage: perf_all [LayerName]\n");
        return 2;
    }

    wchar_t path[32768];
    const DWORD length = GetModuleFileNameW(NULL, path, 32768);
    if (!length || length >= 32768)
        return 2;

    bool found = false;
    printf("FP32 batch=1, average milliseconds over %d timed forwards\n", PERF_ALL_AVG_RUN_COUNT);
    print_row("Operator / input", "CPU-avg", "Vulkan-avg", "CUDA-avg", "Parameters");
    for (const char* layer : layer_names)
    {
        if (argc == 2 && _stricmp(layer, argv[1]) != 0)
            continue;
        found = true;
        compare_layer(path, layer);
    }
    if (!found)
        fprintf(stderr, "Unknown operator: %s\n", argv[1]);
    return found ? 0 : 2;
}
