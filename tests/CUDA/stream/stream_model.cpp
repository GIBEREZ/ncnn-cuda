// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"
#include "gpu.h"
#include "layer.h"
#include "net.h"

#if NCNN_CUDA
#include "layer/cuda/convolution_cuda.h"
#include "layer_type.h"
#include <cuda_profiler_api.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d check failed: %s\n", __func__, __LINE__, #expr); return false; } } while (0)

namespace {

using namespace ncnn;
static const CudaDevice* dev;

enum class ModelStorage { Float32, Float16, BFloat16 };

static bool setup(Net& net, const std::string& dir, bool cuda, bool light, ModelStorage storage = ModelStorage::Float32)
{
    net.opt.num_threads = 1;
    net.opt.lightmode = light;
    net.opt.use_cuda = cuda;
    net.opt.cuda_device_index = dev->info.device_index();
    net.opt.use_packing_layout = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_storage = storage == ModelStorage::Float16;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_storage = storage == ModelStorage::BFloat16;
    net.opt.use_int8_inference = false;
    if (cuda)
        net.set_cuda_device(dev);
    CHECK(!net.load_param((dir + "/squeezenet_v1.1.param").c_str()));
    CHECK(!net.load_model((dir + "/squeezenet_v1.1.bin").c_str()));
    CHECK(net.layers().size() == 75);
    if (cuda)
    {
        for (size_t i = 1; i < net.layers().size(); ++i)
        {
            if (!net.layers()[i]->support_cuda)
            {
                std::fprintf(stderr, "Missing CUDA layer %zu %s\n", i, net.layers()[i]->type.c_str());
                return false;
            }
        }
    }
    return true;
}

static Mat image(int seed)
{
    Mat x(227, 227, 3);
    const float mean[3] = {104.f, 117.f, 123.f};
    for (int q = 0; q < 3; ++q)
    {
        float* p = x.channel(q);
        for (int r = 0; r < 227; ++r)
            for (int col = 0; col < 227; ++col)
                p[r * 227 + col] = (float)((r * (3 + q) + col * (seed + 1) + 17 * seed + q * 23) % 256) - mean[q];
    }
    return x;
}

static bool reference(const Net& cpu, const Mat& x, Mat& y)
{
    Extractor ex = cpu.create_extractor();
    CHECK(!ex.input("data", x) && !ex.extract("prob", y));
    CHECK(!y.empty() && y.w == 1000 && y.elemsize == 4u);
    return true;
}

static bool enqueue(const Net& net, CudaCompute& cmd, const Mat& x, Mat& y)
{
    Extractor ex = net.create_extractor();
    CudaMat probabilities;
    CHECK(!ex.input("data", x) && !ex.extract("prob", probabilities, cmd));
    CHECK(!probabilities.empty() && probabilities.w == 1000 && probabilities.elemsize == 4u);
    CHECK(probabilities.allocator == cmd.blob_allocator());
    cmd.record_download(probabilities, y, net.opt);
    CHECK(!y.empty());
    return true;
}

static bool compare(const Mat& expected, const Mat& actual, float& maximum)
{
    CHECK(!actual.empty() && actual.dims == expected.dims && actual.w == expected.w && actual.h == expected.h);
    CHECK(actual.c == expected.c && actual.elempack == 1 && actual.elemsize == 4u);
    int a = 0, b = 0;
    float sum = 0.f;
    for (int i = 0; i < 1000; ++i)
    {
        const float d = std::fabs(expected[i] - actual[i]);
        maximum = std::max(maximum, d);
        CHECK(std::isfinite(d) && d <= .001f * std::max(1.f, std::fabs(expected[i])));
        if (expected[i] > expected[a]) a = i;
        if (actual[i] > actual[b]) b = i;
        sum += actual[i];
    }
    CHECK(std::fabs(sum - 1.f) < .001f && a == b);
    return true;
}

struct GraphLane
{
    CudaCompute cmd{dev};
    CudaMat x;
    CudaMat y;
    double record_ms = 0;

    int forward(const Net& net)
    {
        Extractor ex = net.create_extractor();
        if (ex.input("data", x)) return -1;
        return ex.extract("prob", y, cmd);
    }

    bool prepare(const Net& net, const Mat& input, const Mat& ref, size_t capacity)
    {
        // Warm up all convolution transforms and persistent handles with the real model.
        cmd.record_upload(input, x, net.opt);
        CHECK(!x.empty() && x.elemsize == ref.elemsize && !forward(net));
        Mat host;
        cmd.record_clone(y, host, net.opt);
        float maximum = 0;
        CHECK(!cmd.submit_and_wait() && !host.empty() && host.w == ref.w && host.elemsize == ref.elemsize);
        if (ref.elemsize == 2u)
            CHECK(!std::memcmp(host.data, ref.data, ref.w * ref.elemsize));
        else
            CHECK(compare(ref, host, maximum));
        y.release();
        const CudaMat* bindings[] = {&x};
        const auto start = std::chrono::steady_clock::now();
        const int ret = cmd.record_graph(bindings, 1, capacity, [&](cudaStream_t) { return forward(net); });
        record_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (ret) std::fprintf(stderr, "Network recording failed with status %d\n", ret);
        CHECK(!ret && !y.empty() && y.w == 1000 && y.elemsize == ref.elemsize && y.allocator == cmd.blob_allocator());
        return true;
    }

    bool replay(const Net& net, const Mat& input, Mat& output)
    {
        CHECK(!cmd.record_upload_into(input, x, net.opt));
        CHECK(!cmd.replay_graph());
        cmd.record_download(y, output, net.opt);
        return !output.empty();
    }
};

static bool network_graph(const std::string& dir, bool light, bool trace, bool perf)
{
    Net cpu, gpu;
    CHECK(setup(cpu, dir, false, light) && setup(gpu, dir, true, light));
    const int count = 8;
    Mat x[count], expected[count], y[count];
    for (int i = 0; i < count; i++)
    {
        x[i] = image(i + 1);
        CHECK(reference(cpu, x[i], expected[i]));
    }
    GraphLane lanes[2];
    CHECK(lanes[0].prepare(gpu, x[0], expected[0], 64u << 20));
    const size_t used = lanes[0].cmd.graph_workspace_used();
    CHECK(used > 0 && used <= (64u << 20));
    CHECK(lanes[1].prepare(gpu, x[1], expected[1], used) && lanes[1].cmd.graph_workspace_used() == used);
    std::printf("Workspace light=%d bytes=%zu\n", (int)light, used);
    CHECK(lanes[0].x.gpu_data != lanes[1].x.gpu_data && lanes[0].y.gpu_data != lanes[1].y.gpu_data);
    if (trace) CHECK(cudaProfilerStart() == cudaSuccess);
    for (int i = 0; i < count; ++i) CHECK(lanes[i % 2].replay(gpu, x[i], y[i]));
    CHECK(!lanes[1].cmd.submit_and_wait() && !lanes[0].cmd.submit_and_wait());
    if (trace) CHECK(cudaProfilerStop() == cudaSuccess);
    float maximum = 0.f;
    for (int i = 0; i < count; ++i) CHECK(compare(expected[i], y[i], maximum));
    std::printf("SqueezeNet FP32 graph light=%d frames=%d record_ms=%.6f,%.6f max_abs=%.9g top1=PASS\n",
                (int)light, count, lanes[0].record_ms, lanes[1].record_ms, maximum);

    if (perf)
    {
        for (int mode = 0; mode < 3; ++mode)
        {
            auto batch = [&](bool use_graph) -> bool {
                for (int i = 0; i < 2; ++i)
                {
                    GraphLane& lane = lanes[mode == 2 ? i : 0];
                    if (use_graph ? !lane.replay(gpu, x[i], y[i]) : !enqueue(gpu, lane.cmd, x[i], y[i])) return false;
                    if (mode == 0 && lane.cmd.submit_and_wait()) return false;
                }
                if (mode == 2 && lanes[1].cmd.submit_and_wait()) return false;
                return mode == 0 || !lanes[0].cmd.submit_and_wait();
            };
            const char* label = mode == 0 ? "serial" : mode == 1 ? "queued" : "two-stream";
            for (bool graph : {false, true})
            {
                CHECK(batch(graph) && compare(expected[0], y[0], maximum) && compare(expected[1], y[1], maximum));
                const auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < 30; ++i) CHECK(batch(graph));
                const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 60.0;
                CHECK(compare(expected[0], y[0], maximum) && compare(expected[1], y[1], maximum));
                std::printf("END_TO_END light=%d mode=%s graph=%d ms_per_frame=%.6f\n", (int)light, label, (int)graph, ms);
            }
        }
    }
    // The output can also be handed to another command before the producer waits.
    GraphLane& a = lanes[0];
    CHECK(!a.cmd.record_upload_into(x[3], a.x, gpu.opt) && !a.cmd.replay_graph());
    CudaMat output = a.y;
    Mat actual;
    lanes[1].cmd.record_clone(output, actual, gpu.opt);
    CHECK(!a.cmd.reset());
    a.y.release();
    CHECK(!lanes[1].cmd.submit_and_wait() && compare(expected[3], actual, maximum));
    lanes[1].cmd.record_clone(output, actual, gpu.opt);
    output.release();
    CHECK(!lanes[1].cmd.submit_and_wait() && compare(expected[3], actual, maximum));
    return true;
}

static bool graph_storage(const std::string& dir, bool light, bool bf16)
{
    Net cpu, gpu;
    CHECK(setup(cpu, dir, false, light) && setup(gpu, dir, true, light, bf16 ? ModelStorage::BFloat16 : ModelStorage::Float16));
    CHECK(gpu.opt.use_fp16_storage == !bf16 && gpu.opt.use_bf16_storage == bf16 && !gpu.opt.use_fp16_arithmetic);
    CHECK(!gpu.opt.use_packing_layout && !gpu.opt.use_fp16_packed);
    int convolutions = 0;
    for (const Layer* layer : gpu.layers())
    {
        if (layer->typeindex != LayerType::Convolution) continue;
        const Convolution_cuda* conv = static_cast<const Convolution_cuda*>(layer);
        CHECK(!conv->weight_blob.empty() && conv->weight_blob.elemsize == 2u && !conv->int8_scale_term);
        CHECK(!conv->bias_term || (!conv->bias_blob.empty() && conv->bias_blob.elemsize == 4u));
        ++convolutions;
    }
    CHECK(convolutions == 26);

    const int count = 8;
    Mat inputs[count], reference_cpu[count], direct[count], results[count];
    CudaCompute plain(dev);
    for (int i = 0; i < count; i++)
    {
        inputs[i] = image(i + 1);
        CHECK(reference(cpu, inputs[i], reference_cpu[i]));
        Extractor ex = gpu.create_extractor();
        CudaMat result;
        CHECK(!ex.input("data", inputs[i]) && !ex.extract("prob", result, plain));
        CHECK(!result.empty() && result.elemsize == 2u && result.allocator == plain.blob_allocator());
        plain.record_clone(result, direct[i], gpu.opt);
    }
    CHECK(!plain.submit_and_wait());

    GraphLane lanes[2];
    CHECK(lanes[0].prepare(gpu, inputs[0], direct[0], 64u << 20));
    const size_t used = lanes[0].cmd.graph_workspace_used();
    CHECK(used && lanes[1].prepare(gpu, inputs[1], direct[1], used));
    CHECK(lanes[1].cmd.graph_workspace_used() == used && lanes[0].x.gpu_data != lanes[1].x.gpu_data);
    for (int i = 0; i < count; ++i)
    {
        GraphLane& lane = lanes[i % 2];
        CHECK(!lane.cmd.record_upload_into(inputs[i], lane.x, gpu.opt) && !lane.cmd.replay_graph());
        lane.cmd.record_clone(lane.y, results[i], gpu.opt);
    }
    CHECK(!lanes[1].cmd.submit_and_wait() && !lanes[0].cmd.submit_and_wait());

    // The narrow-storage tolerances follow tests/CUDA/common/compare.cpp.
    // The graph itself must preserve every output bit of the eager CUDA path.
    const float tolerance = bf16 ? 0.01f : 0.002f;
    float maximum = 0.f;
    for (int i = 0; i < count; ++i)
    {
        const Mat& actual = results[i];
        const Mat& expected = reference_cpu[i];
        CHECK(!actual.empty() && actual.elemsize == 2u && actual.w == 1000 && actual.elempack == 1);
        CHECK(actual.dims == expected.dims && actual.h == expected.h && actual.d == expected.d && actual.c == expected.c);
        CHECK(!direct[i].empty() && direct[i].w == 1000 && direct[i].elemsize == 2u);
        CHECK(!std::memcmp(actual.data, direct[i].data, actual.w * actual.elemsize));
        const unsigned short* values = actual;
        float sum = 0.f, best = -1.f;
        int a = 0, b = 0;
        for (int j = 0; j < 1000; ++j)
        {
            const float v = bf16 ? bfloat16_to_float32(values[j]) : float16_to_float32(values[j]);
            const float diff = std::fabs(expected[j] - v);
            CHECK(std::isfinite(v) && diff <= tolerance * std::max(1.f, std::fabs(expected[j])));
            maximum = std::max(maximum, diff);
            if (expected[j] > expected[a]) a = j;
            if (v > best) { best = v; b = j; }
            sum += v;
        }
        CHECK(a == b && std::fabs(sum - 1.f) <= tolerance);
    }
    std::printf("SqueezeNet %s storage light=%d frames=%d workspace=%zu max_abs=%.9g top1=PASS eager_bits=PASS\n",
                bf16 ? "BF16" : "FP16", (int)light, count, used, maximum);
    return true;
}

static bool run(const std::string& dir, bool light, bool trace, bool perf)
{
    Net cpu, gpu;
    CHECK(setup(cpu, dir, false, light) && setup(gpu, dir, true, light));
    CudaCompute a(dev), b(dev);
    CudaCompute* commands[2] = {&a, &b};
    cudaStream_t sa = nullptr, sb = nullptr;
    CHECK(!a.get_stream(sa) && !b.get_stream(sb) && sa && sb && sa != sb);
    const int count = trace ? 2 : 8;
    std::vector<Mat> x(count), expected(count), y(count);
    for (int i = 0; i < count; ++i)
    {
        x[i] = image(i + 1);
        CHECK(reference(cpu, x[i], expected[i]));
    }
    CHECK(std::memcmp(expected[0].data, expected[1].data, 1000 * 4) != 0);
    for (int i = 0; i < count; ++i)
        CHECK(enqueue(gpu, *commands[i % 2], x[i], y[i]));
    CHECK(!b.submit_and_wait() && !a.submit_and_wait());
    float maximum = 0.f;
    for (int i = 0; i < count; ++i)
        CHECK(compare(expected[i], y[i], maximum));
    std::printf("SqueezeNet FP32 light=%d stream_a=%p stream_b=%p layers=74 frames=%d max_abs=%.9g top1=PASS\n",
                (int)light, (void*)sa, (void*)sb, count, maximum);
    if (trace) return true;

    // The same network and immutable weights are shared, each thread owns its extractor and command.
    bool passed[2] = {false, false};
    auto run_thread = [&](int lane) {
        ScopedCudaDevice scope;
        if (scope.select(dev) != 0) return;
        CudaCompute cmd(dev);
        float max_error = 0.f;
        for (int j = 0; j < 12; ++j)
        {
            int i = (lane + j * 2) % count;
            Mat output;
            if (!enqueue(gpu, cmd, x[i], output) || cmd.reset() || !compare(expected[i], output, max_error)) return;
        }
        passed[lane] = true;
    };
    std::thread first(run_thread, 0), second(run_thread, 1);
    first.join();
    second.join();
    CHECK(passed[0] && passed[1]);
    std::printf("SqueezeNet two host threads light=%d frames=24 PASS\n", (int)light);
    if (!perf) return true;

    for (int mode = 0; mode < 3; ++mode)
    {
        // This is an end-to-end wall-clock measurement with input uploads and output downloads.
        auto batch = [&]() -> bool {
            if (mode == 0)
            {
                if (!enqueue(gpu, a, x[0], y[0]) || a.submit_and_wait()) return false;
                return enqueue(gpu, a, x[1], y[1]) && !a.submit_and_wait();
            }
            if (!enqueue(gpu, a, x[0], y[0]) || !enqueue(gpu, *commands[mode - 1], x[1], y[1])) return false;
            if (mode == 2 && b.submit_and_wait()) return false;
            return !a.submit_and_wait();
        };
        CHECK(batch() && compare(expected[0], y[0], maximum) && compare(expected[1], y[1], maximum));
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 30; ++i) CHECK(batch());
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 60.0;
        CHECK(compare(expected[0], y[0], maximum) && compare(expected[1], y[1], maximum));
        const char* label = mode == 0 ? "serial" : mode == 1 ? "queued" : "two-stream";
        std::printf("END_TO_END light=%d mode=%s ms_per_frame=%.6f\n", (int)light, label, ms);
    }
    return true;
}

// The public Extractor API must select batching for both host and device results.
static bool default_trace(const std::string& dir, bool host)
{
    Net cpu, gpu;
    CHECK(setup(cpu, dir, false, true) && setup(gpu, dir, true, true));
    const int count = 16;
    Mat x[count], expected[count], y[count];
    for (int i = 0; i < count; ++i)
    {
        x[i] = image(i + 5);
        CHECK(reference(cpu, x[i], expected[i]));
    }
    CudaCompute a(dev), b(dev);
    if (!host)
    {
        CHECK(enqueue(gpu, a, x[0], y[0]) && enqueue(gpu, b, x[1], y[1]));
        CHECK(!a.submit_and_wait() && !b.submit_and_wait());
    }
    CHECK(cudaProfilerStart() == cudaSuccess);
    for (int i = 0; i < count; ++i)
    {
        if (host) CHECK(reference(gpu, x[i], y[i]));
        else CHECK(enqueue(gpu, i % 2 ? b : a, x[i], y[i]));
    }
    if (!host) CHECK(!b.submit_and_wait() && !a.submit_and_wait());
    CHECK(cudaProfilerStop() == cudaSuccess);
    float maximum = 0;
    for (int i = 0; i < count; i++) CHECK(compare(expected[i], y[i], maximum));
    std::printf("DEFAULT target=%s frames=%d max_abs=%.9g top1=PASS\n", host ? "Mat" : "CudaMat", count, maximum);
    return true;
}

static bool held_outputs(const std::string& dir, bool light, bool trace)
{
    Net cpu, gpu;
    CHECK(setup(cpu, dir, false, light) && setup(gpu, dir, true, light));
    const int count = 24;
    Mat x[count], expected[count], y[count];
    for (int i = 0; i < count; ++i)
    {
        x[i] = image(i + 5);
        CHECK(reference(cpu, x[i], expected[i]));
    }
    CudaCompute cmd(dev);
    CudaMat kept[count];
    unsigned long long start = 0, resident = 0, released = 0;
    auto usage = [](unsigned long long& bytes) {
#if CUDART_VERSION >= 11020
        cudaMemPool_t pool = dev->blob_memory_pool();
        if (pool) return cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &bytes) == cudaSuccess;
#endif
        bytes = 0;
        return true;
    };
    CHECK(usage(start));
    if (trace) CHECK(cudaProfilerStart() == cudaSuccess);
    auto begin = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i)
    {
        Extractor ex = gpu.create_extractor();
        CHECK(!ex.input("data", x[i]) && !ex.extract("prob", kept[i], cmd));
        CHECK(!kept[i].empty() && kept[i].w == 1000);
        for (int j = 0; j < i; ++j) CHECK(kept[i].gpu_data != kept[j].gpu_data);
    }
    CHECK(!cmd.submit_and_wait());
    const double elapsed = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    if (trace) CHECK(cudaProfilerStop() == cudaSuccess);
    CHECK(usage(resident));
    gpu.clear();
    for (int i = count - 1; i >= 0; --i)
    {
        cmd.record_clone(kept[i], y[i], gpu.opt);
        kept[i].release();
    }
    CHECK(!cmd.submit_and_wait() && usage(released));
    float maximum = 0;
    for (int i = 0; i < count; i++) CHECK(compare(expected[i], y[i], maximum));
    std::printf("HELD light=%d frames=%d start=%llu resident=%llu released=%llu batch_ms=%.6f max_abs=%.9g top1=PASS\n",
                (int)light, count, start, resident, released, elapsed, maximum);
    return true;
}

static bool time_host(const Net& net, const char* backend, bool light, const Mat* x, const Mat* target)
{
    Mat y;
    float maximum = 0;
    auto start = std::chrono::steady_clock::now();
    CHECK(reference(net, x[0], y));
    const double cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    CHECK(compare(target[0], y, maximum));
    Mat outputs[30];
    start = std::chrono::steady_clock::now();
    for (int i = 0; i < 30; i++) CHECK(reference(net, x[i % 4], outputs[i]));
    const double warm = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count() / 30;
    for (int i = 0; i < 30; i++) CHECK(compare(target[i % 4], outputs[i], maximum));
    std::printf("DEFAULT_HOST backend=%s light=%d frames=30 first_ms=%.6f avg_ms=%.6f max_abs=%.9g top1=PASS\n", backend, (int)light, cold, warm, maximum);
    return true;
}

// Start all workers against an uninitialized model cache. More simultaneous streams
// than resident plans exercise Winograd publication, eviction and cross-stream frees.
static bool cold_threads(const std::string& dir, int workers, int frames)
{
    Net cpu, gpu;
    CHECK(setup(cpu, dir, false, true) && setup(gpu, dir, true, true));
    const int count = 12;
    Mat inputs[count], expected[count];
    for (int i = 0; i < count; i++)
    {
        inputs[i] = image(i * 7 + 5);
        CHECK(reference(cpu, inputs[i], expected[i]));
    }
    std::atomic<int> ready{0}, passed{0};
    std::atomic<bool> start{false};
    std::vector<std::thread> pool;
    std::vector<cudaStream_t> streams(workers);
    std::vector<float> error(workers);
    for (int t = 0; t < workers; ++t)
    {
        pool.emplace_back([&, t] {
            ScopedCudaDevice scope;
            CudaCompute cmd(dev);
            const bool valid = !scope.select(dev) && !cmd.get_stream(streams[t]) && streams[t];
            ++ready;
            while (!start.load()) std::this_thread::yield();
            if (!valid) return;
            for (int j = 0; j < frames; j += 2)
            {
                const int a = (t + j) % count;
                const int b = (a + 3) % count;
                Mat first, second;
                if (!enqueue(gpu, cmd, inputs[a], first) || !enqueue(gpu, cmd, inputs[b], second)) return;
                if (cmd.reset() || !compare(expected[a], first, error[t]) || !compare(expected[b], second, error[t])) return;
            }
            ++passed;
        });
    }
    while (ready.load() < workers) std::this_thread::yield();
    start = true;
    for (auto& worker : pool) worker.join();
    CHECK(passed.load() == workers);
    for (int i = 0; i < workers; ++i)
        for (int j = 0; j < i; ++j) CHECK(streams[i] != streams[j]);
    std::printf("COLD_THREADS workers=%d unique_streams=%d frames=%d max_abs=%.9g top1=PASS\n",
                workers, workers, workers * frames, *std::max_element(error.begin(), error.end()));
    return true;
}

static bool default_perf(const std::string& dir, bool light)
{
    Net cpu, gpu;
    CHECK(setup(cpu, dir, false, light) && setup(gpu, dir, true, light));
    Mat x[4], expected[4];
    for (int i = 0; i < 4; ++i)
    {
        x[i] = image(i + 1);
        CHECK(reference(cpu, x[i], expected[i]));
    }
    CHECK(time_host(cpu, "cpu", light, x, expected));
    CHECK(time_host(gpu, "cuda", light, x, expected));
#if NCNN_VULKAN
    cudaDeviceProp prop = {};
    CHECK(cudaGetDeviceProperties(&prop, dev->info.device_index()) == cudaSuccess);
    CHECK(!create_gpu_instance() && vkGetPhysicalDeviceProperties2KHR);
    int vk_index = -1;
    for (int i = 0; i < get_gpu_count(); i++)
    {
        VkPhysicalDeviceIDProperties ids = {};
        ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2KHR properties = {};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR;
        properties.pNext = &ids;
        vkGetPhysicalDeviceProperties2KHR(get_gpu_info(i).physicalDevice(), &properties);
        if (std::memcmp(ids.deviceUUID, prop.uuid.bytes, sizeof(ids.deviceUUID)) == 0)
            vk_index = i;
    }
    CHECK(vk_index >= 0);
    std::printf("PAIRED cuda=%d vulkan=%d device=%s uuid=", dev->info.device_index(), vk_index, prop.name);
    for (unsigned char byte : prop.uuid.bytes) std::printf("%02x", byte);
    std::puts("");
    Net vk;
    vk.opt.use_vulkan_compute = true;
    vk.set_vulkan_device(vk_index);
    CHECK(setup(vk, dir, false, light) && vk.opt.use_vulkan_compute);
    for (size_t i = 1; i < vk.layers().size(); ++i) CHECK(vk.layers()[i]->support_vulkan);
    CHECK(time_host(vk, "vulkan", light, x, expected));
#endif // NCNN_VULKAN
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    dev = get_gpu_device_cuda();
    if (!dev || !dev->is_valid()) return 2;
    const std::string dir = argc > 1 ? argv[1] : "examples";
    if (argc > 2 && !std::strcmp(argv[2], "--stress")) return cold_threads(dir, 4, 64) && cold_threads(dir, 10, 18) ? 0 : 1;
    if (argc > 2 && !std::strcmp(argv[2], "--auto-host")) return default_trace(dir, true) ? 0 : 1;
    if (argc > 2 && !std::strcmp(argv[2], "--auto-hot")) return default_trace(dir, false) ? 0 : 1;
    if (argc > 2 && !std::strcmp(argv[2], "--auto-perf")) return default_perf(dir, true) && default_perf(dir, false) ? 0 : 1;
    if (argc > 2 && !std::strcmp(argv[2], "--auto-hold")) return held_outputs(dir, true, false) && held_outputs(dir, false, false) ? 0 : 1;
    if (argc > 2 && !std::strcmp(argv[2], "--auto-hold-trace")) return held_outputs(dir, true, true) ? 0 : 1;
    if (argc > 2 && (!std::strcmp(argv[2], "--network-graph") || !std::strcmp(argv[2], "--network-trace") || !std::strcmp(argv[2], "--network-perf")))
    {
        const bool trace = !std::strcmp(argv[2], "--network-trace");
        const bool perf = !std::strcmp(argv[2], "--network-perf");
        if (!network_graph(dir, true, trace, perf) || (!trace && !network_graph(dir, false, false, perf))) return 1;
        if (!trace && !perf)
        {
            for (bool bf16 : {false, true})
                for (bool light : {true, false})
                    if (!graph_storage(dir, light, bf16)) return 1;
        }
        return 0;
    }
    const bool trace = argc > 2 && !std::strcmp(argv[2], "--trace");
    const bool perf = argc > 2 && !std::strcmp(argv[2], "--perf");
    // The capture covers both network lifetime and inference, excluding process shutdown.
    if (trace && cudaProfilerStart() != cudaSuccess) return 2;
    const bool pass = run(dir, true, trace, perf) && (trace || run(dir, false, trace, perf));
    if (trace && cudaProfilerStop() != cudaSuccess) return 2;
    return pass ? 0 : 1;
}
#endif // NCNN_CUDA
