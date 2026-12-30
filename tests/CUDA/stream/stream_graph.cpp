// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"
#include "datareader.h"
#include "net.h"
#include "gpu.h"
#include "layer.h"

#if NCNN_CUDA
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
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
        if (std::memcmp((const char*)a.data + q * a.cstep * a.elemsize,
                        (const char*)b.data + q * b.cstep * b.elemsize, (size_t)a.w * a.h * a.d * a.elemsize))
            return false;
    return true;
}

static Mat values(int width, int seed)
{
    Mat m(width);
    for (int i = 0; i < width; i++)
        m[i] = (float)((i * 7 + seed) % 97 - 48) / 8.f;
    return m;
}

static Mat bytes(int width, int seed)
{
    Mat m(width, (size_t)1u, 1);
    for (int i = 0; i < width; i++)
        ((unsigned char*)m.data)[i] = (unsigned char)(i * 13 + seed);
    return m;
}

struct Chain
{
    explicit Chain(int kind) : cmd(dev), opt(options(kind)), bits(kind),
        relu(create_layer_cuda("ReLU")), absval(create_layer_cuda("AbsVal")),
        copy(create_layer_cuda("DeepCopy")), ref_relu(create_layer_naive("ReLU")),
        ref_abs(create_layer_naive("AbsVal"))
    {
    }

    bool init(int width, int kernels, int seed)
    {
        depth = kernels;
        CHECK(relu && absval && ref_relu && ref_abs && copy && relu->support_cuda && absval->support_cuda && copy->support_cuda);
        relu->cudadev = absval->cudadev = copy->cudadev = dev;
        ParamDict pd;
        pd.set(0, .125f);
        CHECK(!relu->load_param(pd) && !ref_relu->load_param(pd));
        CHECK(!cmd.get_stream(stream) && stream);
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        CHECK(opt.blob_cudaallocator);
        Mat host = bits == 8 ? bytes(width, seed) : values(width, seed);
        cmd.record_upload(host, input, opt);
        CHECK(!input.empty() && input.elemsize == (bits == 32 ? 4u : bits == 8 ? 1u : 2u));
        output.create_like(input, opt.blob_cudaallocator);
        CHECK(!output.empty() && output.gpu_data != input.gpu_data);
        CHECK(!cmd.submit_and_wait());
        return reference(host);
    }

    bool reference(const Mat& host)
    {
        expected = host.clone();
        if (bits != 8)
        {
            CHECK(!ref_relu->forward_inplace(expected, options()));
            if (depth > 1)
                CHECK(!ref_abs->forward_inplace(expected, options()));
        }
        return true;
    }

    bool update(int seed)
    {
        Mat host = bits == 8 ? bytes(input.w, seed) : values(input.w, seed);
        void* p = input.gpu_data;
        cmd.record_upload(host, input, opt);
        CHECK(!input.empty() && input.gpu_data == p);
        return reference(host);
    }

    int enqueue(cudaStream_t bound)
    {
        if (bound != stream) return -1;
        ++callbacks;
        if (bits == 8)
            return copy->forward(input, output, cmd, opt);
        int ret = relu->forward(input, output, cmd, opt);
        for (int i = 1; !ret && i < depth; ++i)
            ret = (i % 2 ? absval : relu)->forward_inplace(output, cmd, opt);
        return ret;
    }

    bool capture()
    {
        const CudaMat* bindings[] = {&input, &output};
        const int before = callbacks;
        const auto start = std::chrono::steady_clock::now();
        int ret = cmd.record_graph(bindings, 2, [&](cudaStream_t bound) { return enqueue(bound); });
        record_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        CHECK(!ret && callbacks == before + 1);
        return true;
    }

    bool verify()
    {
        Mat actual;
        cmd.record_download(output, actual, opt);
        CHECK(!cmd.submit_and_wait());
        CHECK(equal(expected, actual));
        return true;
    }

    CudaCompute cmd;
    Option opt;
    int bits;
    int depth = 0;
    int callbacks = 0;
    double record_us = 0;
    cudaStream_t stream = nullptr;
    CudaMat input, output;
    Mat expected;
    std::unique_ptr<Layer> relu, absval, copy, ref_relu, ref_abs;
};

static bool replay(int bits)
{
    Chain a(bits), b(bits);
    CHECK(a.init(1025, 7, 11) && b.init(257, 4, 19));
    CHECK(a.stream != b.stream && a.input.gpu_data != b.input.gpu_data);
    CHECK(a.capture() && b.capture());
    for (int i = 0; i < 17; i++)
    {
        if (i)
            CHECK(a.update(11 + i) && b.update(19 + 2 * i));
        CHECK(!a.cmd.replay_graph() && !b.cmd.replay_graph());
        CHECK(b.verify() && a.verify());
    }
    CHECK(a.callbacks == 1 && b.callbacks == 1);
    a.input.release();
    CHECK(!a.cmd.replay_graph() && a.verify());
    CHECK(!a.cmd.reset() && a.cmd.replay_graph() != 0);
    CHECK(!b.cmd.reset() && b.capture() && !b.cmd.replay_graph() && b.verify());
    return true;
}

static void CUDART_CB unused_host_callback(void*)
{
}

static bool fixed_upload()
{
    Chain c(32);
    CHECK(c.init(257, 4, 71));
    void* input = c.input.gpu_data;
    void* output = c.output.gpu_data;
    CudaMat alias(c.input);
    Mat first = values(257, 1);
    CHECK(!c.cmd.record_upload_into(first, c.input, c.opt));
    CHECK(c.input.gpu_data == input && alias.gpu_data == input && !c.cmd.submit_and_wait());
    CHECK(c.capture());
    std::vector<Mat> outputs(48), expected(48);
    for (int i = 0; i < (int)outputs.size(); ++i)
    {
        Mat frame = values(257, 3 * i + 7);
        CHECK(c.reference(frame));
        expected[i] = c.expected;
        if (i % 2)
            c.cmd.record_upload(frame, c.input, c.opt);
        else
            CHECK(!c.cmd.record_upload_into(frame, alias, c.opt));
        frame.fill(-1.f);
        CHECK(c.input.gpu_data == input && c.output.gpu_data == output);
        CHECK(!c.cmd.replay_graph());
        c.cmd.record_download(c.output, outputs[i], c.opt);
    }
    CHECK(!c.cmd.submit_and_wait());
    for (size_t i = 0; i < outputs.size(); ++i)
        CHECK(equal(outputs[i], expected[i]));
    CHECK(c.callbacks == 1);
    Mat wrong = values(258, 7);
    c.cmd.record_upload(wrong, c.input, c.opt);
    CHECK(c.input.gpu_data == input && c.cmd.replay_graph() != 0 && c.cmd.reset() != 0);
    CHECK(c.input.gpu_data == input);
    CudaMat empty;
    CHECK(c.cmd.record_upload_into(first, empty, c.opt) != 0 && empty.empty() && c.cmd.reset() != 0);
    Option half = c.opt;
    half.use_fp16_storage = true;
    CHECK(c.cmd.record_upload_into(first, c.input, half) != 0 && c.cmd.reset() != 0);
    CudaCompute other(dev);
    CHECK(other.record_upload_into(first, c.input, options()) != 0 && other.reset() != 0);
    CHECK(c.input.gpu_data == input && !c.cmd.record_upload_into(first, c.input, c.opt));
    CHECK(c.reference(first) && c.capture() && !c.cmd.replay_graph() && c.verify());
    return true;
}

static bool graph_memory()
{
    CudaCompute cmd(dev);
    CudaAllocator* pool = cmd.blob_allocator();
    CHECK(pool);
    CudaMat x(37, 5, (size_t)1, pool), y(37, 5, (size_t)1, pool);
    CHECK(!x.empty() && !y.empty());
    const CudaMat* all[] = {&x, &y};
    auto fill = [&](cudaStream_t stream) {
        return (int)cudaMemsetAsync(y.gpu_data, 0, y.alloc_bytes, stream);
    };
    auto copy = [&](cudaStream_t stream) {
        return (int)cudaMemcpy2DAsync((unsigned char*)y.gpu_data + 2, 37, (const unsigned char*)x.gpu_data + 1, 37, 35, 5, cudaMemcpyDeviceToDevice, stream);
    };
    CHECK(cmd.record_graph(all, 1, fill) != 0);
    CHECK(cmd.record_graph(all, 1, copy) != 0);
    CHECK(!cmd.record_graph(all, 2, [&](cudaStream_t stream) {
        return cudaMemsetAsync(x.gpu_data, 43, x.alloc_bytes, stream) == cudaSuccess && !fill(stream) ? copy(stream) : -1;
    }));
    CHECK(!cmd.replay_graph());
    Mat out;
    cmd.record_clone(y, out, options(8));
    CHECK(!cmd.submit_and_wait() && !out.empty());
    for (int i = 0; i < 185; ++i)
        CHECK(((const unsigned char*)out.data)[i] == (i % 37 < 2 ? 0 : 43));
    return true;
}

static bool concurrent_capture()
{
    CudaCompute writer(dev), reader(dev);
    Option opt = options(8);
    const Mat src = bytes(257, 31);
    CudaMat storage;
    writer.record_clone(src, storage, opt);
    CHECK(!storage.empty() && !writer.submit_and_wait() && reader.blob_allocator());
    const CudaMat* bindings[] = {&storage};
    std::atomic<bool> ready{false}, finished{false};
    Mat observed;
    std::thread worker;
    int submitted = writer.record_graph(bindings, 1, [&](cudaStream_t s) -> int {
        if (cudaMemsetAsync(storage.gpu_data, 52, src.w, s) != cudaSuccess) return -1;
        worker = std::thread([&]() {
            ScopedCudaDevice scope;
            const int selected = scope.select(dev);
            ready = true;
            if (!selected)
                reader.record_clone(storage, observed, opt);
            finished = true;
        });
        while (!ready) std::this_thread::yield();
        const auto timeout = std::chrono::steady_clock::now() + std::chrono::milliseconds(40);
        while (!finished && std::chrono::steady_clock::now() < timeout)
            std::this_thread::yield();
        return 0;
    });
    if (worker.joinable()) worker.join();
    CHECK(!submitted && !reader.submit_and_wait() && equal(observed, src));
    CHECK(!writer.replay_graph());
    Mat after;
    reader.record_clone(storage, after, opt);
    CHECK(!reader.submit_and_wait() && !writer.submit_and_wait() && !after.empty());
    for (int i = 0; i < src.w; ++i) CHECK(((unsigned char*)after.data)[i] == 52);
    return true;
}

// A result can outlive the command which lent us the stream. Its last reference
// can disappear during somebody else's recording, including on another thread.
static bool capture_allocations(int action)
{
    CudaMat previous;
    CudaAllocator* pool = nullptr;
    {
        CudaCompute owner(dev);
        pool = owner.blob_allocator();
        CHECK(pool);
        previous.create(65537, (size_t)1u, pool);
        CHECK(!previous.empty() && !owner.submit_and_wait());
    }

    CudaCompute cmd(dev);
    CHECK(cmd.blob_allocator() == pool);
    const Option opt = options(8);
    const Mat input = bytes(257, 11);
    CudaMat x;
    cmd.record_clone(input, x, opt);
    CHECK(!x.empty() && !cmd.submit_and_wait());
    const CudaMat* bindings[] = {&x};
    std::thread worker;
    std::atomic<bool> ready{false}, done{false};
    bool ok = false;
    int ret = -1;
    try
    {
        ret = cmd.record_graph(bindings, 1, [&](cudaStream_t s) -> int {
            if (cudaMemsetAsync(x.gpu_data, 47, input.w, s) != cudaSuccess)
                return -1;
            if (action == 0 || action == 3)
            {
                previous.release();
                ok = cudaGetLastError() == cudaSuccess;
                if (action == 3) throw std::runtime_error("release during capture");
            }
            else
            {
                worker = std::thread([&]() {
                    ScopedCudaDevice scope;
                    const int selected = scope.select(dev);
                    ready = true;
                    if (selected == 0)
                    {
                        if (action == 1)
                        {
                            previous.release();
                            ok = cudaGetLastError() == cudaSuccess;
                        }
                        else
                        {
                            CudaMat other(4097, (size_t)1u, pool);
                            ok = !other.empty();
                            other.release();
                            ok = cudaGetLastError() == cudaSuccess && ok;
                        }
                    }
                    done = true;
                });
                while (!ready) std::this_thread::yield();
                const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(30);
                while (!done && std::chrono::steady_clock::now() < until)
                    std::this_thread::yield();
            }
            return 0;
        });
    }
    catch (const std::runtime_error&)
    {
        CHECK(action == 3 && ok && cmd.reset() != 0);
        ret = cmd.record_graph(bindings, 1, [&](cudaStream_t s) {
            return (int)cudaMemsetAsync(x.gpu_data, 47, input.w, s);
        });
    }
    if (worker.joinable()) worker.join();
    CHECK(ok && ret == 0);
    CHECK(!cmd.replay_graph() && !cmd.replay_graph());
    Mat after;
    cmd.record_clone(x, after, opt);
    CHECK(!cmd.reset() && !after.empty());
    for (int i = 0; i < input.w; i++) CHECK(((unsigned char*)after.data)[i] == 47);
    CudaMat next(65537, (size_t)1u, pool);
    CHECK(!next.empty());
    next.release();
    return !cmd.submit_and_wait();
}

#if CUDART_VERSION >= 11020
static bool graph_pool()
{
    cudaMemPool_t pool = dev->blob_memory_pool();
    CHECK(pool);
    uint64_t initial = 0;
    CUDA_OK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &initial));
    auto threshold = [&](uint64_t expected) {
        uint64_t actual = 0;
        CUDA_OK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &actual));
        CHECK(actual == expected);
        return true;
    };
    CudaCompute a(dev), b(dev);
    CudaMat x, y, left, right;
    const Mat input = values(257, 9);
    const Option opt = options();
    a.record_clone(input, x, opt);
    b.record_clone(input, y, opt);
    CHECK(!a.submit_and_wait() && !b.submit_and_wait());
    const CudaMat* bindings[] = {&x, &y};
    const size_t cap_a = 1u << 20;
    const size_t cap_b = 2u << 20;
    auto build_a = [&](cudaStream_t) {
        a.record_clone(x, left, opt);
        return left.empty() ? -100 : 0;
    };
    auto build_b = [&](cudaStream_t) {
        b.record_clone(y, right, opt);
        return right.empty() ? -100 : 0;
    };
    CHECK(a.record_graph(bindings, 1, cap_a, [](cudaStream_t) { return -100; }) == -100);
    a.reset();
    CHECK(threshold(initial));
    CHECK(!a.record_graph(bindings, 1, cap_a, build_a) && threshold(initial + cap_a));
    CHECK(!b.record_graph(bindings + 1, 1, cap_b, build_b) && threshold(initial + cap_a + cap_b));
    CHECK(!b.replay_graph() && !a.replay_graph() && !a.reset());
    CHECK(threshold(initial + cap_a + cap_b));
    right.release();
    CHECK(!b.reset() && threshold(initial + cap_a));
    Mat result;
    b.record_download(left, result, opt);
    CHECK(!b.submit_and_wait() && equal(input, result));
    left.release();
    CHECK(threshold(initial));

    // Respect an application setting both before capture and while the graph is alive.
    uint64_t custom = 0;
    CUDA_OK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &custom));
    CHECK(!a.record_graph(bindings, 1, cap_a, build_a) && threshold(custom));
    left.release();
    CHECK(!a.reset() && threshold(custom));
    CUDA_OK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &initial));
    CHECK(!a.record_graph(bindings, 1, cap_a, build_a) && threshold(initial + cap_a));
    custom = 128u << 20;
    CUDA_OK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &custom));
    left.release();
    CHECK(!a.reset() && threshold(custom));
    CUDA_OK(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &initial));
    return true;
}
#endif // CUDART_VERSION >= 11020

static bool graph_workspace()
{
    CudaCompute reader(dev);
    CudaMat saved;
    Option opt = options();
    const Mat initial = values(257, 43);
    Mat actual;
    {
        CudaCompute writer(dev);
        CudaMat x, first, y;
        opt.blob_cudaallocator = writer.blob_allocator();
        writer.record_clone(initial, x, opt);
        CHECK(!x.empty() && !writer.submit_and_wait());
        const CudaMat* bindings[] = {&x};
        auto build = [&](cudaStream_t) -> int {
            writer.record_clone(x, first, opt);
            writer.record_clone(first, y, opt);
            return first.empty() || y.empty() ? -100 : 0;
        };
        CHECK(writer.record_graph(bindings, 1, (size_t)-1, build) != 0);
        CHECK(writer.record_graph(bindings, 1, 64, build) == -100);
        CHECK(first.empty() && y.empty() && writer.reset() == -100);
        CHECK(writer.record_graph(bindings, 1, x.alloc_bytes * 2, build) == -100);
        CHECK(!first.empty() && y.empty() && writer.reset() == -100);
        first.release();
        const size_t capacity = ((x.alloc_bytes + 255) / 256) * 256 + x.alloc_bytes;
        CHECK(!writer.record_graph(bindings, 1, capacity, build));
        CHECK(writer.graph_workspace_used() == capacity);
        CHECK(first.refcount && y.refcount && first.refcount != y.refcount && *first.refcount == 1 && *y.refcount == 1);
        CHECK(first.allocator == writer.blob_allocator() && y.allocator == first.allocator);
        CHECK((uintptr_t)first.gpu_data % 256 == 0 && (uintptr_t)y.gpu_data % 256 == 0);
        CHECK((unsigned char*)y.gpu_data - (unsigned char*)first.gpu_data == (ptrdiff_t)(capacity - y.alloc_bytes));
        first.release();
        CHECK(!writer.replay_graph());
        saved = y;
        y.release();
        reader.record_download(saved, actual, options());
        CHECK(!writer.reset() && !reader.submit_and_wait() && equal(initial, actual));
        CHECK(!writer.graph_workspace_used());
        CHECK(writer.record_graph(bindings, 1, 4096, [&](cudaStream_t) {
            CudaMat bad(4, (size_t)4, reader.blob_allocator());
            return bad.empty() ? 0 : 1;
        }) != 0);
        writer.reset();
    }
    CudaMat detached;
    reader.record_clone(saved, detached, options());
    saved.release();
    reader.record_download(detached, actual, options());
    CHECK(!reader.submit_and_wait() && equal(initial, actual));
    return true;
}

static bool graph_reuse()
{
    CudaCompute cmd(dev), reader(dev);
    Option opt = options();
    opt.blob_cudaallocator = cmd.blob_allocator();
    CudaMat x, y;
    Mat host = values(257, 41);
    cmd.record_clone(host, x, opt);
    CHECK(!x.empty() && !cmd.submit_and_wait());
    const size_t capacity = ((x.alloc_bytes + 255) / 256) * 256 + x.alloc_bytes;
    const CudaMat* bound[] = {&x};
    auto build = [&](cudaStream_t) -> int {
        CudaMat tmp;
        cmd.record_clone(x, tmp, opt);
        if (tmp.empty()) return -1;
        void* a = tmp.gpu_data;
        CudaMat held = tmp;
        tmp.release();
        cmd.record_clone(held, tmp, opt);
        if (tmp.empty() || tmp.gpu_data == a) return -1;
        void* b = tmp.gpu_data;
        held.release();
        for (int i = 0; i < 64; i++)
        {
            cmd.record_clone(tmp, tmp, opt);
            if (tmp.empty()) return -100;
            if (tmp.gpu_data != (i % 2 ? b : a)) return -1;
        }
        y = tmp;
        return 0;
    };
    CHECK(!cmd.record_graph(bound, 1, capacity, build));
    CHECK(cmd.graph_workspace_used() == capacity);
    for (int n = 0; n < 3; n++)
    {
        Mat value = values(257, 71 + n);
        CHECK(!cmd.record_upload_into(value, x, opt) && !cmd.replay_graph());
        Mat actual;
        reader.record_download(y, actual, options());
        CHECK(!reader.submit_and_wait() && equal(actual, value));
    }
    CHECK(!cmd.reset());
    return true;
}

static void CUDART_CB delay_write(void*)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(35));
}

static bool graph_prerequisites()
{
    CudaCompute cmd(dev), producer(dev);
    cudaStream_t src, dst;
    CHECK(!producer.get_stream(src) && !cmd.get_stream(dst) && src != dst);
    CHECK(cmd.wait_for_event(nullptr) != 0);
    Option opt = options(8);
    Mat initial = bytes(2051, 17);
    CudaMat x, y;
    cmd.record_clone(initial, x, opt);
    cmd.record_clone(initial, y, opt);
    CHECK(!cmd.submit_and_wait() && !x.empty() && !y.empty());
    for (int capture = 0; capture < 2; capture++)
    {
        const int fill = capture ? 85 : 21;
        cudaEvent_t ready;
        CUDA_OK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CUDA_OK(cudaLaunchHostFunc(src, delay_write, nullptr));
        CUDA_OK(cudaMemsetAsync(x.gpu_data, fill, x.w, src));
        CUDA_OK(cudaEventRecord(ready, src));
        auto copy = [&](cudaStream_t stream) -> int {
            if (cmd.wait_for_event(ready) || cmd.wait_for_event(ready)) return -1;
            return (int)cudaMemcpyAsync(y.gpu_data, x.gpu_data, x.w, cudaMemcpyDeviceToDevice, stream);
        };
        const CudaMat* bindings[] = {&x, &y};
        CHECK(!(capture ? cmd.record_graph(bindings, 2, copy) : copy(dst)));
        CUDA_OK(cudaEventDestroy(ready));
        if (capture) CHECK(!cmd.replay_graph() && !cmd.replay_graph());
        Mat actual;
        cmd.record_clone(y, actual, opt);
        CHECK(!cmd.submit_and_wait() && !actual.empty() && actual.w == initial.w && actual.elemsize == 1u);
        for (int i = 0; i < actual.w; i++) CHECK(((unsigned char*)actual.data)[i] == fill);
    }
    CHECK(!producer.submit_and_wait());
    return true;
}

#if NCNN_INT8
// Exercise native INT8 im2col/GEMM and both output types. Powers of two give
// an exact reference also for the FP32 dequantization and bias path.
static bool int8_convolution(bool requantize)
{
    CudaWeightAllocator pool(dev);
    std::unique_ptr<Layer> cpu(create_layer_naive("Convolution"));
    std::unique_ptr<Layer> gpu(create_layer_cuda("Convolution"));
    CHECK(cpu && gpu && gpu->support_cuda);
    gpu->cudadev = dev;
    const int channels = 4, outputs = 8;
    const int weight_count = outputs * channels * 9;
    ParamDict pd;
    pd.set(0, outputs);
    pd.set(1, 3);
    pd.set(4, 1);
    pd.set(5, 1);
    pd.set(6, weight_count);
    pd.set(8, requantize ? 101 : 1);
    CHECK(!cpu->load_param(pd) && !gpu->load_param(pd));
    Mat weights[] = {Mat(weight_count, (size_t)1u), Mat(outputs), Mat(outputs), Mat(1), Mat(1)};
    for (int i = 0; i < weight_count; ++i) ((signed char*)weights[0].data)[i] = (signed char)((11 * i + 3) % 31 - 15);
    for (int i = 0; i < outputs; ++i) weights[1][i] = (i - 3) / 32.f;
    weights[2].fill(128.f);
    weights[3][0] = 32.f;
    weights[4][0] = 64.f;
    CHECK(!cpu->load_model(ModelBinFromMatArray(weights)) && !gpu->load_model(ModelBinFromMatArray(weights)));
    Option opt = options(8);
    opt.use_int8_arithmetic = true;
    Option ref = opt;
    ref.use_cuda = false;
    Option upload = opt;
    upload.blob_cudaallocator = &pool;
    CudaTransfer transfer(dev);
    CHECK(!gpu->upload_model(transfer, upload) && !transfer.submit_and_wait());

    CudaCompute a(dev), b(dev);
    CudaCompute* cmds[] = {&a, &b};
    CudaMat in[2], out[2];
    Mat x[6], expected[6], actual[6];
    for (int i = 0; i < 6; i++)
    {
        x[i].create(7, 5, channels, (size_t)1u);
        for (int q = 0; q < channels; ++q)
        {
            signed char* p = x[i].channel(q);
            for (int j = 0; j < 35; ++j) p[j] = (signed char)((j * 17 + q * 9 + i * 53) % 255 - 127);
        }
        CHECK(!cpu->forward(x[i], expected[i], ref));
        CHECK(!expected[i].empty() && expected[i].elemsize == (requantize ? 1u : 4u));
    }
    for (int i = 0; i < 2; ++i)
    {
        CudaCompute& cmd = *cmds[i];
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        cmd.record_upload(x[i], in[i], opt);
        CHECK(!in[i].empty() && in[i].elemsize == 1u);
        cudaStream_t stream = nullptr;
        CHECK(!cmd.get_stream(stream) && stream);
        auto forward = [&](cudaStream_t active) { return active == stream ? gpu->forward(in[i], out[i], cmd, opt) : -1; };
        CHECK(!forward(stream));
        Mat warm;
        cmd.record_clone(out[i], warm, opt);
        CHECK(!cmd.submit_and_wait() && equal(expected[i], warm));
        out[i].release();
        const CudaMat* bindings[] = {&in[i]};
        const size_t capacity = i == 0 ? (40u << 20) : a.graph_workspace_used();
        CHECK(!cmd.record_graph(bindings, 1, capacity, forward));
        CHECK(cmd.graph_workspace_used() > (4u << 20) && out[i].elemsize == expected[i].elemsize);
        CHECK(!i || cmd.graph_workspace_used() == capacity);
    }
    CHECK(in[0].gpu_data != in[1].gpu_data && out[0].gpu_data != out[1].gpu_data);
    for (int i = 0; i < 6; ++i)
    {
        const int lane = i % 2;
        CudaCompute& cmd = *cmds[lane];
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        CHECK(!cmd.record_upload_into(x[i], in[lane], opt) && !cmd.replay_graph());
        cmd.record_clone(out[lane], actual[i], opt);
    }
    CHECK(!b.submit_and_wait() && !a.submit_and_wait());
    for (int i = 0; i < 6; ++i) CHECK(equal(expected[i], actual[i]));
    return true;
}
#endif // NCNN_INT8

static bool graph_convolution3d()
{
    CudaWeightAllocator pool(dev);
    std::unique_ptr<Layer> cpu(create_layer_naive("Convolution3D"));
    std::unique_ptr<Layer> gpu(create_layer_cuda("Convolution3D"));
    CHECK(cpu && gpu && gpu->support_cuda);
    gpu->cudadev = dev;
    const int channels = 16;
    const int weights_count = channels * channels * 27;
    ParamDict pd;
    pd.set(0, channels);
    pd.set(1, 3);
    pd.set(4, 1);
    pd.set(5, 1);
    pd.set(6, weights_count);
    CHECK(!cpu->load_param(pd) && !gpu->load_param(pd));
    Mat weights[] = {values(weights_count, 7), values(channels, 11)};
    for (int i = 0; i < weights_count; i++) weights[0][i] /= 256.f;
    CHECK(!cpu->load_model(ModelBinFromMatArray(weights)) && !gpu->load_model(ModelBinFromMatArray(weights)));
    Option upload = options();
    upload.blob_cudaallocator = &pool;
    CudaTransfer transfer(dev);
    CHECK(!gpu->upload_model(transfer, upload) && !transfer.submit_and_wait());
    Mat host[6], expected[6];
    Option ref = options();
    ref.use_cuda = false;
    for (int i = 0; i < 6; i++)
    {
        host[i].create(7, 5, 3, channels, (size_t)4u);
        for (int q = 0; q < channels; q++)
        {
            float* p = host[i].channel(q);
            for (int j = 0; j < 105; j++) p[j] = (float)((i * 7 + j + q * 11) % 41 - 20) / 16.f;
        }
        CHECK(!cpu->forward(host[i], expected[i], ref) && !expected[i].empty());
    }
    auto reference = [](const Mat& out, const Mat& expected) -> bool {
        CHECK(!out.empty() && out.dims == 4 && out.w == 7 && out.h == 5 && out.d == 3 && out.c == 16 && out.elemsize == 4u);
        for (int q = 0; q < out.c; ++q)
        {
            const float* p = out.channel(q);
            const float* e = expected.channel(q);
            for (int j = 0; j < 105; j++)
                CHECK(std::fabs(p[j] - e[j]) <= .001f * std::max(1.f, std::fabs(e[j])));
        }
        return true;
    };
    CudaCompute first(dev), second(dev);
    CudaCompute* commands[] = {&first, &second};
    cudaStream_t streams[2] = {};
    CHECK(!first.get_stream(streams[0]) && !second.get_stream(streams[1]) && streams[0] != streams[1]);
    bool passed[2] = {};
    auto run = [&](int lane) -> bool {
        ScopedCudaDevice scope;
        CHECK(!scope.select(dev));
        CudaCompute& cmd = *commands[lane];
        Option opt = options();
        opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
        CudaMat x, y;
        cmd.record_upload(host[lane], x, opt);
        CHECK(!x.empty());
        auto forward = [&](cudaStream_t s) { return s == streams[lane] ? gpu->forward(x, y, cmd, opt) : -1; };
        CHECK(!forward(streams[lane]));
        Mat warm;
        cmd.record_download(y, warm, opt);
        CHECK(!cmd.submit_and_wait() && reference(warm, expected[lane]));
        y.release();
        const CudaMat* bindings[] = {&x};
        CHECK(!cmd.record_graph(bindings, 1, 40u << 20, forward));
        Mat actual[3];
        for (int n = 0; n < 3; ++n)
        {
            CHECK(!cmd.record_upload_into(host[n * 2 + lane], x, opt) && !cmd.replay_graph());
            cmd.record_download(y, actual[n], opt);
        }
        CHECK(!cmd.submit_and_wait());
        for (int n = 0; n < 3; ++n) CHECK(reference(actual[n], expected[n * 2 + lane]));
        return true;
    };
    std::thread a([&]() { passed[0] = run(0); });
    std::thread b([&]() { passed[1] = run(1); });
    a.join();
    b.join();
    CHECK(passed[0] && passed[1]);
    return true;
}

static bool graph_submission()
{
    CudaCompute cmd(dev), other(dev);
    Option opt = options();
    CudaMat x, y, other_input, unbound;
    Mat input = values(257, 19), result;
    cmd.record_clone(input, x, opt);
    cmd.record_clone(input, unbound, opt);
    other.record_clone(input, other_input, opt);
    CHECK(!cmd.submit_and_wait() && !other.submit_and_wait());
    const CudaMat* bindings[] = {&x};
    auto capture = [&](const CudaMat& source) {
        return cmd.record_graph(bindings, 1, 4096, [&](cudaStream_t stream) {
            return cmd.submit(source, [&](cudaStream_t active) {
                if (active != stream) return -1;
                cmd.record_clone(source, y, opt);
                if (y.empty()) return -100;
                return cmd.submit(y, [&](cudaStream_t current) {
                    if (current != active) return -1;
                    return (int)cudaMemsetAsync(y.gpu_data, 0, sizeof(float), current);
                });
            });
        });
    };
    CHECK(capture(other_input) != 0 && cmd.reset() != 0 && y.empty());
    CHECK(capture(unbound) != 0 && cmd.reset() != 0 && y.empty());
    CHECK(!capture(x) && !cmd.replay_graph());
    cmd.record_clone(y, result, opt);
    input[0] = 0.f;
    CHECK(!cmd.submit_and_wait() && equal(input, result));
    return true;
}

static bool graph_multiple_outputs()
{
    const char* model = "7767517\n3 3\nInput source 0 1 x\nReLU first 1 1 x hidden 0=0.25\nReLU second 1 1 hidden out 0=0.5\n";
    Net gpu, cpu;
    DataReader weights;
    for (Net* net : {&gpu, &cpu})
    {
        net->opt = options();
        net->opt.lightmode = false;
        net->opt.use_cuda = net == &gpu;
        CHECK(!net->load_param_mem(model) && !net->load_model(weights));
    }
    CHECK(gpu.layers()[1]->support_cuda && gpu.layers()[2]->support_cuda);

    CudaCompute cmd(dev);
    CudaMat x, y, hidden, alias, unbound;
    Mat input = values(257, 42);
    cmd.record_clone(input, x, gpu.opt);
    cmd.record_clone(input, unbound, gpu.opt);
    CHECK(!cmd.submit_and_wait());
    const CudaMat* bindings[] = {&x};
    CHECK(cmd.record_graph(bindings, 1, [&](cudaStream_t) { return cmd.wait_for(unbound); }) != 0);
    CHECK(cmd.reset() != 0);
    CHECK(!cmd.record_graph(bindings, 1, 4096, [&](cudaStream_t) -> int {
        Extractor ex = gpu.create_extractor();
        if (ex.input("x", x) || ex.extract("out", y, cmd)) return -1;
        if (ex.extract("hidden", hidden, cmd) || ex.extract("x", alias, cmd)) return -2;
        return 0;
    }));
    CHECK(!hidden.empty() && !y.empty() && alias.gpu_data == x.gpu_data && hidden.gpu_data != y.gpu_data);
    for (int i = 0; i < 3; i++)
    {
        input = values(257, 43 + i);
        Mat output, middle, expected, expected_middle;
        Extractor reference = cpu.create_extractor();
        CHECK(!reference.input("x", input) && !reference.extract("out", expected));
        CHECK(!reference.extract("hidden", expected_middle));
        CHECK(!cmd.record_upload_into(input, x, gpu.opt) && !cmd.replay_graph());
        cmd.record_clone(y, output, gpu.opt);
        cmd.record_clone(hidden, middle, gpu.opt);
        CHECK(!cmd.submit_and_wait() && equal(output, expected) && equal(middle, expected_middle));
    }
    return true;
}

static bool errors()
{
    Chain c(32), other(32);
    CHECK(c.init(29, 4, 9) && other.init(29, 4, 12));
    CudaCompute& cmd = c.cmd;
    const CudaMat* bindings[] = {&c.input, &c.output};
    const CudaMat* foreign[] = {&other.input};
    auto empty = [](cudaStream_t) { return 0; };
    CHECK(cmd.replay_graph() != 0 && cmd.record_graph(nullptr, 0, empty) != 0);
    CHECK(cmd.record_graph(foreign, 1, empty) != 0);
    CHECK(cmd.record_graph(bindings, 2, empty) != 0);
    CHECK(cmd.record_graph(bindings, 2, [](cudaStream_t) { return -73; }) == -73);
    CHECK(cmd.record_graph(bindings, 2, [](cudaStream_t s) { return (int)cudaLaunchHostFunc(s, unused_host_callback, nullptr); }) != 0);
    cmd.reset();

    CHECK(cmd.record_graph(bindings, 2, [&](cudaStream_t) {
        CudaMat invalid;
        invalid.create_like(c.input, c.opt.blob_cudaallocator);
        return invalid.empty() ? 0 : 1;
    }) != 0);
    cmd.reset();
    CHECK(cmd.record_graph(bindings, 2, [&](cudaStream_t) {
        Mat invalid;
        cmd.record_download(c.input, invalid, c.opt);
        return 0;
    }) != 0);
    cmd.reset();
    CHECK(cmd.record_graph(bindings, 2, [&](cudaStream_t) { return cmd.submit_and_wait(); }) != 0);
    cmd.reset();
    CHECK(cmd.record_graph(bindings, 2, [&](cudaStream_t) {
        cudaStream_t s;
        return other.cmd.get_stream(s);
    }) != 0);
    cmd.reset();

    bool caught = false;
    try
    {
        cmd.record_graph(bindings, 2, [](cudaStream_t) -> int { throw std::runtime_error("capture"); });
    }
    catch (const std::runtime_error&)
    {
        caught = true;
    }
    CHECK(caught);
    cudaStreamCaptureStatus state = cudaStreamCaptureStatusActive;
    CUDA_OK(cudaStreamIsCapturing(c.stream, &state));
    CHECK(state == cudaStreamCaptureStatusNone);
    cmd.reset();
    CHECK(c.capture());
    CHECK(cmd.record_graph(bindings, 2, empty) != 0);
    CHECK(!cmd.replay_graph() && c.verify());
    return true;
}

struct Timing
{
    double event_us = 0;
    double submit_us = 0;
};

static bool time_chain(Chain& c, bool graph, Timing& timing)
{
    auto execute = [&]() { return graph ? c.cmd.replay_graph() : c.enqueue(c.stream); };
    CHECK(!execute() && c.verify());
    cudaEvent_t start, stop;
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    const int loops = 30;
    for (int i = 0; i < loops; i++)
    {
        CUDA_OK(cudaEventRecord(start, c.stream));
        const auto t = std::chrono::steady_clock::now();
        CHECK(!execute());
        timing.submit_us += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count();
        CUDA_OK(cudaEventRecord(stop, c.stream));
        CUDA_OK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
        timing.event_us += 1000.0 * ms;
    }
    timing.event_us /= loops;
    timing.submit_us /= loops;
    CUDA_OK(cudaEventDestroy(stop));
    CUDA_OK(cudaEventDestroy(start));
    return c.verify();
}

static bool perf()
{
    std::printf("width,kernels,record_us,eager_gpu_us,graph_gpu_us,eager_submit_us,graph_submit_us\n");
    for (int width : {257, 65536, 1048576})
    {
        for (int kernels : {4, 16, 64})
        {
            Chain c(32);
            CHECK(c.init(width, kernels, 17) && c.capture());
            Timing eager, graph;
            CHECK(time_chain(c, false, eager) && time_chain(c, true, graph));
            std::printf("%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f\n", width, kernels, c.record_us,
                        eager.event_us, graph.event_us, eager.submit_us, graph.submit_us);
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    dev = get_gpu_device_cuda();
    if (!dev || !dev->is_valid()) return 2;
    if (argc == 2 && !std::strcmp(argv[1], "--perf")) return perf() ? 0 : 1;
    if (argc == 2 && !std::strcmp(argv[1], "--trace")) return replay(32) ? 0 : 1;
    if (argc == 2 && !std::strcmp(argv[1], "--conv3d")) return graph_convolution3d() ? 0 : 1;
    int failed = 0;
    for (int bits : {32, 16, 17, 8})
    {
        bool pass = replay(bits);
        std::printf("graph %s %s\n", bits == 32 ? "FP32" : bits == 16 ? "FP16" : bits == 17 ? "BF16" : "INT8 copy", pass ? "PASS" : "FAIL");
        if (!pass) failed++;
    }
#if NCNN_INT8
    for (bool requantize : {false, true})
    {
        const bool ok = int8_convolution(requantize);
        std::printf("graph INT8 convolution to %s %s\n", requantize ? "INT8" : "FP32", ok ? "PASS" : "FAIL");
        if (!ok) failed++;
    }
#endif // NCNN_INT8
    bool pass = fixed_upload();
    std::printf("graph fixed upload %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = graph_memory();
    std::printf("graph memory bindings %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = concurrent_capture();
    std::printf("graph concurrent capture %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    const char* allocation_test[] = {"previous release", "concurrent release", "concurrent allocation", "unwind release"};
    for (int i = 0; i < 4; i++)
    {
        pass = capture_allocations(i);
        std::printf("graph %s %s\n", allocation_test[i], pass ? "PASS" : "FAIL");
        if (!pass) failed++;
    }
#if CUDART_VERSION >= 11020
    if (dev->blob_memory_pool())
    {
        pass = graph_pool();
        std::printf("graph pool lifetime %s\n", pass ? "PASS" : "FAIL");
        if (!pass) failed++;
    }
    else
        std::printf("graph pool lifetime SKIP (stream-ordered pool unavailable)\n");
#endif // CUDART_VERSION >= 11020
    pass = graph_workspace();
    std::printf("graph workspace %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = graph_reuse();
    std::printf("graph workspace reuse %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = graph_prerequisites();
    std::printf("graph external prerequisites %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = graph_convolution3d();
    std::printf("graph shared Convolution3D %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = graph_submission();
    std::printf("graph shared submission %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = graph_multiple_outputs();
    std::printf("graph multiple outputs %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    pass = errors();
    std::printf("graph errors %s\n", pass ? "PASS" : "FAIL");
    if (!pass) failed++;
    return failed ? 1 : 0;
}
#endif // NCNN_CUDA
