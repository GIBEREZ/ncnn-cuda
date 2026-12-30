// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"
#include "datareader.h"
#include "gpu.h"
#include "layer.h"
#include "net.h"

#if NCNN_CUDA
#include <algorithm>
#include <cuda_profiler_api.h>
#include <cmath>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d check failed: %s\n", __func__, __LINE__, #expr); return false; } } while (0)
#define CUDA_OK(expr) do { const cudaError_t error = (expr); if (error != cudaSuccess) { std::fprintf(stderr, "%s:%d %s: %s\n", __func__, __LINE__, #expr, cudaGetErrorString(error)); return false; } } while (0)

namespace {

using namespace ncnn;
static const CudaDevice* dev;

static Option options(int bits = 32)
{
    Option opt;
    opt.use_cuda = true;
    opt.cuda_device_index = dev->info.device_index();
    opt.num_threads = 1;
    opt.use_packing_layout = false;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = bits == 16;
    opt.use_bf16_storage = bits == 17;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = bits == 8;
    opt.use_int8_arithmetic = false;
    opt.use_int8_inference = bits == 8;
    return opt;
}

static bool equal(const Mat& a, const Mat& b)
{
    if (a.empty() || b.empty() || a.dims != b.dims || a.w != b.w || a.h != b.h || a.d != b.d ||
        a.c != b.c || a.elemsize != b.elemsize || a.elempack != b.elempack)
        return false;
    for (int q = 0; q < a.c; q++)
    {
        if (a.elemsize == 4u)
        {
            const float* x = (const float*)a.data + q * a.cstep;
            const float* y = (const float*)b.data + q * b.cstep;
            for (int j = 0; j < a.w * a.h * a.d; j++)
                if (x[j] != y[j])
                {
                    std::fprintf(stderr, "q=%d i=%d expected=%g actual=%g\n", q, j, x[j], y[j]);
                    return false;
                }
        }
        else if (std::memcmp((const char*)a.data + q * a.cstep * a.elemsize,
                             (const char*)b.data + q * b.cstep * b.elemsize, (size_t)a.w * a.h * a.d * a.elemsize))
            return false;
    }
    return true;
}

static Mat values(int width, int seed)
{
    Mat m(width);
    for (int i = 0; i < width; i++)
        m[i] = (float)((i * 7 + seed) % 97 - 48) / 8.f;
    return m;
}

// No capture or replay API is used in this test. Nsight traces check submission counts.
static const char chain[] = "7767517\n4 4\nInput in 0 1 x\nReLU a 1 1 x a 0=0.25\nAbsVal b 1 1 a b\nReLU c 1 1 b out\n";
static const char forked[] = "7767517\n7 8\nInput first 0 1 x\nInput second 0 1 y\nSplit s 1 2 x a b\nReLU r 1 1 a u 0=0.25\nAbsVal f 1 1 b v\nBinaryOp plus 2 1 u v uv 0=0\nBinaryOp add 2 1 uv y out 0=0\n";
static const char copy_chain[] = "7767517\n3 3\nInput in 0 1 x\nDeepCopy a 1 1 x a\nDeepCopy b 1 1 a out\n";

static bool setup(Net& net, const char* model, bool gpu, bool light, int bits = 32)
{
    net.opt = options(bits);
    net.opt.use_cuda = gpu;
    net.opt.lightmode = light;
    DataReader empty;
    CHECK(!net.load_param_mem(model) && !net.load_model(empty));
    if (gpu)
    {
        CHECK(net.opt.use_cuda);
        for (const Layer* layer : net.layers())
            if (!layer->bottoms.empty())
                CHECK(layer->support_cuda);
    }
    return true;
}

static bool forward(const Net& net, const Mat& input, Mat& out, const Mat& y = Mat())
{
    Extractor ex = net.create_extractor();
    CHECK(!ex.input("x", input));
    if (!y.empty()) CHECK(!ex.input("y", y));
    CHECK(!ex.extract("out", out, input.elemsize == 1u ? 1 : 0) && !out.empty());
    return true;
}

static bool host_frames(bool light, bool trace)
{
    Net cpu, gpu;
    CHECK(setup(cpu, chain, false, light) && setup(gpu, chain, true, light));
    const int widths[] = {257, 257, 513, 513, 257, 1, 257, 513};
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int i = 0; i < 8; i++)
    {
        Mat x = values(widths[i], 13 * i + 2), expected, actual;
        CHECK(forward(cpu, x, expected) && forward(gpu, x, actual));
        CHECK(equal(expected, actual));
    }
    if (trace) CUDA_OK(cudaProfilerStop());
    std::printf("Mat light=%d frames=8 shapes=3 PASS\n", (int)light);
    return true;
}

static bool repeated_input(bool light, bool device_input)
{
    Net cpu, gpu;
    CHECK(setup(cpu, forked, false, light) && setup(gpu, forked, true, light));
    Extractor ex = gpu.create_extractor();
    CudaCompute src(dev), cmd(dev);
    for (int i = 0; i < 9; i++)
    {
        const int width = i < 4 ? 73 : 79;
        Mat x = values(width, 11 * i + 4), y = values(width, 7 * i + 3), expected, actual;
        CHECK(forward(cpu, x, expected, y));
        if (device_input)
        {
            CudaMat a, b;
            src.record_upload(x, a, gpu.opt);
            src.record_upload(y, b, gpu.opt);
            CHECK(!a.empty() && !b.empty() && !ex.input("x", a) && !ex.input("y", b));
        }
        else
            CHECK(!ex.input("x", x) && !ex.input("y", y));

        CudaMat output;
        CHECK(!ex.extract("out", output, cmd) && !output.empty());
        cmd.record_download(output, actual, gpu.opt);
        Mat cached;
        CHECK(!cmd.submit_and_wait() && !src.submit_and_wait() && equal(expected, actual));
        CHECK(!ex.extract("out", cached) && equal(expected, cached));
        if (!light)
        {
            CudaMat left, right;
            CHECK(!ex.extract("a", left, cmd) && !ex.extract("b", right, cmd));
            CHECK(!left.empty() && left.gpu_data == right.gpu_data);
            Mat original;
            cmd.record_download(right, original, gpu.opt);
            CHECK(!cmd.submit_and_wait() && equal(x, original));
        }
    }
    std::printf("Extractor reuse + Split + join light=%d device_input=%d PASS\n", (int)light, (int)device_input);
    return true;
}

static bool queued(CudaCompute& a, CudaCompute& b, int bits, bool light, bool trace)
{
    Net cpu, gpu;
    const char* model = bits == 8 ? copy_chain : chain;
    CHECK(setup(cpu, model, false, light, bits == 8 ? bits : 32));
    CHECK(setup(gpu, model, true, light, bits));
    cudaStream_t first = nullptr, second = nullptr;
    CHECK(!a.get_stream(first) && !b.get_stream(second) && first && second && first != second);
    const int count = 16;
    Mat x[count], expected[count], actual[count];
    for (int i = 0; i < count; i++)
    {
        if (bits == 8)
        {
            x[i].create(19, 5, 3, (size_t)1u);
            for (int q = 0; q < 3; ++q)
            {
                signed char* c = x[i].channel(q);
                for (int j = 0; j < 95; j++) c[j] = (signed char)((13 * j + 31 * i + q) % 255 - 127);
            }
        }
        else x[i] = values(4097, 11 * i + 1);
        CHECK(forward(cpu, x[i], expected[i]));
    }
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int i = 0; i < count; ++i)
    {
        CudaCompute& cmd = i % 2 ? b : a;
        Extractor ex = gpu.create_extractor();
        CudaMat out;
        CHECK(!ex.input("x", x[i]) && !ex.extract("out", out, cmd) && !out.empty());
        CHECK(out.allocator == cmd.blob_allocator() && out.elemsize == (bits == 8 ? 1u : bits == 32 ? 4u : 2u));
        cmd.record_download(out, actual[i], gpu.opt);
        CHECK(!actual[i].empty());
    }
    CHECK(!b.submit_and_wait() && !a.submit_and_wait());
    if (trace) CUDA_OK(cudaProfilerStop());
    for (int i = 0; i < count; i++) CHECK(equal(expected[i], actual[i]));
    std::printf("CudaMat streams=%p,%p bits=%d light=%d queued=%d PASS\n", (void*)first, (void*)second, bits, (int)light, count);
    return true;
}

static bool outstanding(bool light)
{
    Net cpu, gpu;
    CHECK(setup(cpu, chain, false, light) && setup(gpu, chain, true, light));
    const int count = 32;
    CudaCompute cmd(dev), reader(dev);
    CudaMat kept[count];
    Mat expected[count], actual[count];
    for (int i = 0; i < count; i++)
    {
        Mat x = values(71 + (i / 16) * i, 3 * i + 6);
        CHECK(forward(cpu, x, expected[i]));
        Extractor ex = gpu.create_extractor();
        CHECK(!ex.input("x", x) && !ex.extract("out", kept[i], cmd) && !kept[i].empty());
        for (int j = 0; j < i; j++) CHECK(kept[i].gpu_data != kept[j].gpu_data);
        if (i == 8) CHECK(!cmd.reset());
    }
    gpu.clear();
    for (int i = count - 1; i >= 0; --i)
    {
        reader.record_download(kept[i], actual[i], options());
        kept[i].release();
    }
    CHECK(!reader.submit_and_wait() && !cmd.submit_and_wait());
    for (int i = 0; i < count; ++i) CHECK(equal(expected[i], actual[i]));
    std::printf("Retained outputs light=%d held=%d eviction + reset + net.clear + reverse read PASS\n", (int)light, count);
    return true;
}

class HostScale : public Layer
{
public:
    HostScale() { one_blob_only = true; }
    int forward(const Mat& x, Mat& y, const Option& opt) const override
    {
        if (x.dims != 1 || x.elemsize != 4u || x.elempack != 1) return -1;
        y.create_like(x, opt.blob_allocator);
        if (y.empty()) return -100;
        for (int i = 0; i < x.w; ++i) y[i] = x[i] * -2.f;
        return 0;
    }
};

static Layer* create_host(void*) { return new HostScale; }

static bool mixed(bool dynamic, bool trace)
{
    const char* spec = dynamic
        ? "7767517\n7 7\nInput in 0 1 x\nInput offset 0 1 offsets\nReLU a 1 1 x a 0=0.25\nAbsVal b 1 1 a b\nCrop crop 2 1 b offsets cropped 0=-233\nAbsVal f 1 1 cropped f\nReLU c 1 1 f out 0=0.125\n"
        : "7767517\n6 6\nInput in 0 1 x\nReLU a 1 1 x a 0=0.25\nAbsVal b 1 1 a b\nHostScale scale 1 1 b z\nReLU c 1 1 z c 0=0.125\nAbsVal d 1 1 c out\n";
    Net cpu, gpu;
    for (Net* n : {&cpu, &gpu})
    {
        n->opt = options();
        n->opt.use_cuda = n == &gpu;
        DataReader empty;
        CHECK(!n->register_custom_layer("HostScale", create_host));
        CHECK(!n->load_param_mem(spec) && !n->load_model(empty));
    }
    CHECK(gpu.layers()[dynamic ? 2 : 1]->support_cuda && gpu.layers().back()->support_cuda);
    CHECK(dynamic ? gpu.layers()[4]->support_cuda : !gpu.layers()[3]->support_cuda);
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int i = 0; i < 6; i++)
    {
        Mat x = values(1025, i * 3), offsets(4);
        int* params = (int*)offsets.data;
        params[0] = i * 7 + 1;
        params[1] = params[2] = 0;
        params[3] = 237;
        Mat expected, actual;
        for (const Net* n : {&cpu, &gpu})
        {
            Extractor ex = n->create_extractor();
            CHECK(!ex.input("x", x));
            if (dynamic) CHECK(!ex.input("offsets", offsets));
            CHECK(!ex.extract("out", n == &cpu ? expected : actual));
        }
        CHECK(equal(expected, actual) && actual.w == (dynamic ? 237 : 1025));
    }
    if (trace) CUDA_OK(cudaProfilerStop());
    std::printf("Segment boundary=%s frames=6 PASS\n", dynamic ? "dynamic-Crop" : "HostScale");
    return true;
}

static bool reload(bool trace)
{
    cudaStream_t s = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    {
        CudaBlobAllocator allocator(dev, s);
        CudaCompute cmd(allocator);
        Net cpu, gpu;
        const char* replacement = "7767517\n4 4\nInput in 0 1 x\nReLU a 1 1 x a 0=0.5\nAbsVal b 1 1 a b\nReLU c 1 1 b out\n";
        if (trace) CUDA_OK(cudaProfilerStart());
        for (int j = 0; j < 3; j++)
        {
            const char* spec = j == 1 ? replacement : chain;
            CHECK(setup(cpu, spec, false, true) && setup(gpu, spec, true, true));
            for (int i = 0; i < 3; i++)
            {
                Mat x = values(513, i + 2), expected, actual;
                CHECK(forward(cpu, x, expected));
                Extractor ex = gpu.create_extractor();
                CudaMat out;
                CHECK(!ex.input("x", x) && !ex.extract("out", out, cmd));
                CHECK(!out.empty() && out.allocator == &allocator);
                cmd.record_download(out, actual, gpu.opt);
                CHECK(!cmd.reset() && equal(expected, actual));
            }
            gpu.clear();
            cpu.clear();
        }
        if (trace) CUDA_OK(cudaProfilerStop());
    }
    CUDA_OK(cudaStreamDestroy(s));
    std::printf("Borrowed command across model reloads PASS\n");
    return true;
}

static bool memorydata(bool trace)
{
    const char* model = "7767517\n2 2\nMemoryData constant 0 1 data 0=1537\nAbsVal abs 1 1 data out\n";
    Mat weights = values(1537, 23);
    Net cpu, gpu;
    for (Net* n : {&cpu, &gpu})
    {
        n->opt = options();
        n->opt.use_cuda = n == &gpu;
        CHECK(!n->load_param_mem(model));
        CHECK(n->load_model((const unsigned char*)weights.data) == 1537 * sizeof(float));
    }
    CHECK(gpu.layers()[0]->support_cuda && gpu.layers()[1]->support_cuda);
    Mat expected;
    CHECK(!cpu.create_extractor().extract("out", expected));
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int i = 0; i < 6; ++i)
    {
        Mat actual;
        CHECK(!gpu.create_extractor().extract("out", actual) && equal(expected, actual));
        actual[0] = -111.f;
    }
    if (trace) CUDA_OK(cudaProfilerStop());
    std::printf("MemoryData without external input frames=6 PASS\n");
    return true;
}

static bool large_inplace(bool trace)
{
    // 16 MiB, three in-place layers, no temporary storage. Compare the pool's
    // live bytes, not its reserved pages or memory held by the CUDA driver.
    const int width = 4 * 1024 * 1024;
    const unsigned long long input_bytes = (unsigned long long)width * sizeof(float);
    Net gpu, cpu;
    CHECK(setup(cpu, chain, false, true) && setup(gpu, chain, true, true));
    CudaCompute cmd(dev);
    unsigned long long start = 0, resident = 0, released = 0;
    auto usage = [](unsigned long long& value) {
#if CUDART_VERSION >= 11020
        cudaMemPool_t pool = dev->blob_memory_pool();
        if (pool) return cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &value) == cudaSuccess;
#endif
        value = 0;
        return true;
    };
    CHECK(usage(start));
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int i = 0; i < 3; i++)
    {
        Mat input = values(width, 23 * i + 1), expected, actual;
        CHECK(forward(cpu, input, expected));
        Extractor ex = gpu.create_extractor();
        CudaMat result;
        CHECK(!ex.input("x", input) && !ex.extract("out", result, cmd) && !result.empty());
        cmd.record_download(result, actual, gpu.opt);
        CHECK(!cmd.submit_and_wait() && equal(expected, actual));
    }
    if (trace) CUDA_OK(cudaProfilerStop());
    CHECK(usage(resident));
    gpu.clear();
    cudaStream_t stream = nullptr;
    CHECK(!cmd.get_stream(stream) && stream);
    CUDA_OK(cudaStreamSynchronize(stream));
    CHECK(usage(released));
    std::printf("INPLACE_POOL frames=3 input=%llu initial=%llu resident=%llu released=%llu cpu=PASS\n", input_bytes, start, resident, released);
    if (resident != start)
    {
        CHECK(resident >= start + input_bytes && resident < start + 2 * input_bytes);
        CHECK(released == start);
    }
    return true;
}

static bool deep_graph(bool trace)
{
    const int count = 2048;
    const std::string length = std::to_string(count + 1);
    std::string param = "7767517\n" + length + " " + length + "\nInput start 0 1 x0\n";
    for (int i = 0; i < count; ++i)
    {
        const std::string id = std::to_string(i);
        param += "ReLU r" + id + " 1 1 x" + id + " x" + std::to_string(i + 1) + "\n";
    }
    Net gpu;
    CHECK(setup(gpu, param.c_str(), true, true));
    std::unique_ptr<Layer> cpu(create_layer_naive("ReLU"));
    ParamDict pd;
    Option opt;
    opt.num_threads = 1;
    CHECK(cpu && !cpu->load_param(pd) && !cpu->create_pipeline(opt));
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int pass = 0; pass < 3; pass++)
    {
        Mat input = values(19, 35 + pass), expected = input.clone(), actual;
        for (int i = 0; i < count; i++) CHECK(!cpu->forward_inplace(expected, opt));
        Extractor ex = gpu.create_extractor();
        CHECK(!ex.input(0, input) && !ex.extract(count, actual) && equal(expected, actual));
    }
    if (trace) CUDA_OK(cudaProfilerStop());
    CHECK(!cpu->destroy_pipeline(opt));
    std::printf("Deep dependency chain layers=%d frames=3 PASS\n", count);
    return true;
}

class CountedAllocator : public CudaAllocator
{
public:
    CountedAllocator() : CudaAllocator(dev) {}
    void* fastMalloc(size_t size) override
    {
        void* ptr = nullptr;
        if (cudaMalloc(&ptr, size) != cudaSuccess)
            return nullptr;
        ++outstanding;
        return ptr;
    }
    void fastFree(void* ptr) override
    {
        if (cudaFree(ptr) == cudaSuccess)
            --outstanding;
    }
    std::atomic<int> outstanding{0};
};

static bool cache_history(bool trace, bool custom = false)
{
    CountedAllocator allocator;
    const char* spec = custom
        ? "7767517\n8 10\nInput iq 0 1 q\nInput ik 0 1 k\nInput iv 0 1 v\nInput ipk 0 1 pk\nInput ipv 0 1 pv\nReLU pre 1 1 q a 0=0.125\nSDPA attention 5 3 a k v pk pv b cached_k cached_v 7=1\nAbsVal post 1 1 b out\n"
        : "7767517\n6 8\nInput iq 0 1 q\nInput ik 0 1 k\nInput iv 0 1 v\nInput ipk 0 1 pk\nInput ipv 0 1 pv\nSDPA attention 5 3 q k v pk pv out cached_k cached_v 7=1\n";
    Net cpu, gpu;
    for (Net* n : {&cpu, &gpu})
    {
        n->opt = options();
        n->opt.use_cuda = n == &gpu;
        n->opt.kvcache_max_seqlen_hint = 5;
        DataReader empty;
        CHECK(!n->load_param_mem(spec) && !n->load_model(empty));
    }
    CHECK(gpu.layers().back()->support_cuda);
    CudaCompute cmd(dev);
    float maximum = 0;
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int sequence = 0; sequence < 3; ++sequence)
    {
        Mat key, value;
        CudaMat cuda_key, cuda_value;
        // x86 SDPA packs its private cache in panels. Feed that cache back to the
        // CPU model and check CUDA's row-major cache against the original tokens.
        Mat logical_key(32, 7, 1), logical_value(32, 7, 1);
        for (int frame = 0; frame < 5; ++frame)
        {
            const int rows = frame == 0 ? 3 : 1;
            Mat q(32, rows, 2), k(32, rows, 1), v(32, rows, 1);
            int serial = frame * 13 + sequence * 17;
            for (Mat* input : {&q, &k, &v})
            {
                float* data = (float*)input->data;
                for (size_t j = 0; j < input->total(); ++j) data[j] = (float)((serial++ * 7) % 101 - 50) / 64.f;
            }
            const int offset = frame ? frame + 2 : 0;
            std::memcpy(logical_key.row(offset), k.data, (size_t)rows * 32 * sizeof(float));
            std::memcpy(logical_value.row(offset), v.data, (size_t)rows * 32 * sizeof(float));
            Extractor ref = cpu.create_extractor();
            Extractor ex = gpu.create_extractor();
            if (custom) ex.set_kvcache_cudaallocator(&allocator);
            for (Extractor* e : {&ref,&ex}) CHECK(!e->input("q",q) && !e->input("k",k) && !e->input("v",v));
            if (frame)
            {
                CHECK(!ref.input("pk", key) && !ref.input("pv", value));
                CHECK(!ex.input("pk", cuda_key) && !ex.input("pv", cuda_value));
            }
            Mat expected;
            CHECK(!ref.extract("out", expected) && !ref.extract("cached_k", key) && !ref.extract("cached_v", value));
            CudaMat out, next_key, next_value;
            CHECK(!ex.extract("out", out, cmd) && !ex.extract("cached_k", next_key, cmd) && !ex.extract("cached_v", next_value, cmd));
            CHECK(!out.empty() && !next_key.empty() && !next_value.empty());
            if (custom) CHECK(next_key.allocator == &allocator && next_value.allocator == &allocator);
            CHECK(next_key.h == frame + 3 && next_value.h == frame + 3);
            if (!frame) CHECK(next_key.cstep == 5 * 32 && next_value.cstep == 5 * 32);
            if (frame && cuda_key.cstep / cuda_key.w >= (size_t)next_key.h)
                CHECK(cuda_key.gpu_data == next_key.gpu_data && cuda_value.gpu_data == next_value.gpu_data);
            if (frame && cuda_key.cstep / cuda_key.w < (size_t)next_key.h)
                CHECK(cuda_key.gpu_data != next_key.gpu_data && cuda_value.gpu_data != next_value.gpu_data);
            Mat actual, actual_key, actual_value;
            cmd.record_clone(out, actual, gpu.opt);
            cmd.record_clone(next_key, actual_key, gpu.opt);
            cmd.record_clone(next_value, actual_value, gpu.opt);
            CHECK(!cmd.submit_and_wait() && !actual_key.empty() && !actual_value.empty());
            CHECK(actual_key.w == 32 && actual_value.w == 32 && actual_key.c == 1 && actual_value.c == 1);
            const size_t bytes = (size_t)(frame + 3) * 32 * sizeof(float);
            CHECK(!std::memcmp(logical_key.data, actual_key.data, bytes));
            CHECK(!std::memcmp(logical_value.data, actual_value.data, bytes));
            CHECK(actual.w == expected.w && actual.h == expected.h && actual.c == expected.c && actual.elemsize == sizeof(float));
            for (int channel = 0; channel < actual.c; ++channel)
            {
                const float* a = actual.channel(channel);
                const float* b = expected.channel(channel);
                for (int j = 0; j < actual.w * actual.h; ++j)
                {
                    float diff = std::fabs(a[j] - b[j]);
                    CHECK(std::isfinite(diff) && diff <= 0.001f);
                    maximum = std::max(maximum,diff);
                }
            }
            cuda_key = next_key;
            cuda_value = next_value;
        }
    }
    if (trace) CUDA_OK(cudaProfilerStop());
    CHECK(!allocator.outstanding.load());
    std::printf("SDPA KV prefill + reserved append + growth custom=%d frames=15 max_abs=%g PASS\n", (int)custom, maximum);
    return true;
}

static bool scan(bool trace)
{
    // A raw allocator cannot allocate inside capture. The CUB temporary buffer must
    // be a slice of this graph's workspace on both the first and subsequent calls.
    const char* spec = "7767517\n3 3\nInput in 0 1 x\nCumulativeSum sum 1 1 x y 0=0\nAbsVal abs 1 1 y out\n";
    Net gpu, cpu;
    CHECK(setup(cpu, spec, false, true) && setup(gpu, spec, true, true));
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int width : {1, 129, 100000})
    {
        for (int frame = 0; frame < 3; frame++)
        {
            Mat x = values(width, frame * 11 + 4), expected, actual;
            CHECK(forward(cpu, x, expected) && forward(gpu, x, actual) && equal(expected, actual));
        }
    }
    if (trace) CUDA_OK(cudaProfilerStop());
    std::printf("CumulativeSum CUB workspace sizes=3 frames=9 PASS\n");
    return true;
}

static bool conv3d(bool trace)
{
    const char* spec = "7767517\n3 3\nInput in 0 1 x\nConvolution3D conv3 1 1 x z 0=16 1=3 4=1 6=6912\nReLU relu 1 1 z out 0=0.25\n";
    std::vector<float> weights(6913);
    for (size_t i = 1; i < weights.size(); i++) weights[i] = ((int)(i * 13 % 29) - 14) * (1.f / 256);
    Net cpu, gpu;
    for (Net* n : {&cpu, &gpu})
    {
        n->opt = options();
        n->opt.use_cuda = n == &gpu;
        CHECK(!n->load_param_mem(spec));
        CHECK(n->load_model((const unsigned char*)weights.data()) == weights.size() * sizeof(float));
    }
    CHECK(gpu.layers()[1]->support_cuda && gpu.layers()[2]->support_cuda);
    CudaCompute a(dev), b(dev);
    Mat expected[6], actual[6], x[6];
    for (int i = 0; i < 6; i++)
    {
        x[i].create(9, 7, 5, 16);
        for (int q = 0; q < 16; q++)
        {
            float* p = x[i].channel(q);
            for (int j = 0; j < 315; j++) p[j] = (float)((j + 7 * q + 13 * i) % 31 - 15) / 32.f;
        }
        CHECK(forward(cpu, x[i], expected[i]));
    }
    if (trace) CUDA_OK(cudaProfilerStart());
    for (int i = 0; i < 6; i++)
    {
        CudaCompute& cmd = i % 2 ? a : b;
        Extractor ex = gpu.create_extractor();
        CudaMat y;
        CHECK(!ex.input("x", x[i]) && !ex.extract("out", y, cmd) && !y.empty());
        cmd.record_download(y, actual[i], gpu.opt);
    }
    CHECK(!a.submit_and_wait() && !b.submit_and_wait());
    if (trace) CUDA_OK(cudaProfilerStop());
    float maximum = 0;
    for (int i = 0; i < 6; i++)
    {
        CHECK(!actual[i].empty() && actual[i].w == 9 && actual[i].h == 7 && actual[i].d == 5 && actual[i].c == 16);
        for (int q = 0; q < 16; ++q)
        {
            const float* a = expected[i].channel(q);
            const float* b = actual[i].channel(q);
            for (int j = 0; j < 315; ++j)
            {
                const float diff = std::fabs(a[j] - b[j]);
                CHECK(std::isfinite(diff) && diff < 0.001f);
                maximum = std::max(maximum, diff);
            }
        }
    }
    std::printf("Convolution3D cold + replay two streams max_abs=%g PASS\n", maximum);
    return true;
}

static bool run(const std::string& mode)
{
    if (mode == "host") return host_frames(true, true);
    if (mode == "mixed") return mixed(false, true);
    if (mode == "crop") return mixed(true, true);
    if (mode == "external") return reload(true);
    if (mode == "conv3d") return conv3d(true);
    if (mode == "scan") return scan(true);
    if (mode == "memory") return memorydata(true);
    if (mode == "kv") return cache_history(true);
    if (mode == "custom") return cache_history(true, true);
    if (mode == "deep") return deep_graph(true);
    if (mode == "large") return large_inplace(true);
    if (mode == "budget") return large_inplace(false);
    CudaCompute a(dev), b(dev);
    if (mode == "inplace" || mode == "ordinary") return queued(a, b, 32, mode == "inplace", true);
    if (mode == "copy") return queued(a, b, 8, true, true);
    if (mode == "repeat") return repeated_input(false, false);
    CHECK(mode == "all");
    CHECK(scan(false) && memorydata(false) && cache_history(false) && cache_history(false, true) && deep_graph(false));
    CHECK(mixed(false, false) && mixed(true, false) && reload(false) && conv3d(false));
    for (bool light : {false, true})
    {
        CHECK(host_frames(light, false) && outstanding(light));
        for (int bits : {32, 16, 17, 8}) CHECK(queued(a, b, bits, light, false));
        CHECK(repeated_input(light, false) && repeated_input(light, true));
    }
    return true;
}
} // namespace

int main(int argc, char** argv)
{
    dev = ncnn::get_gpu_device_cuda();
    if (!dev || !dev->is_valid()) return 2;
    return run(argc > 1 ? argv[1] : "all") ? 0 : 1;
}
#endif // NCNN_CUDA
