// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"
#include "datareader.h"
#include "gpu.h"
#include "layer.h"
#include "net.h"

#if NCNN_CUDA
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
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

static bool unique_streams()
{
    // Use a private device so an invalid duplicate return cannot contaminate later tests.
    CudaDevice device(dev->info.device_index());
    cudaStream_t s = device.acquire_stream();
    CHECK(s);
    device.reclaim_stream(s);
    device.reclaim_stream(s);
    CudaAllocator* x = nullptr;
    CudaAllocator* y = nullptr;
    cudaStream_t a = device.acquire_stream(x);
    cudaStream_t b = device.acquire_stream(y);
    CHECK(a && b && a != b && x && y && x != y);
    unsigned flags = 0;
    CUDA_OK(cudaStreamGetFlags(a, &flags));
    CHECK(flags & cudaStreamNonBlocking);
    device.reclaim_stream(a);
    device.reclaim_stream(b);
    cudaEvent_t e = device.acquire_event();
    CHECK(e);
    device.reclaim_event(e);
    device.reclaim_event(e);
    cudaEvent_t f = device.acquire_event();
    cudaEvent_t g = device.acquire_event();
    CHECK(f && g && f != g);
    device.reclaim_event(f);
    device.reclaim_event(g);
    return true;
}

static void CUDART_CB delay(void*)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(65));
}

// Delay only the writer. A consumer missing a CUDA event can observe the previous bytes.
static bool handoff(int mode)
{
    CudaCompute owner(dev), consumer(dev);
    cudaStream_t a = nullptr, b = nullptr;
    CHECK(!owner.get_stream(a) && !consumer.get_stream(b) && a != b);
    Option opt = options(8);
    CudaMat input(4097, (size_t)1, owner.blob_allocator());
    CudaMat out(4097, (size_t)1, consumer.blob_allocator());
    CHECK(!input.empty() && !out.empty());
    CUDA_OK(cudaMemsetAsync(input.gpu_data, 0x11, input.w, a));
    CUDA_OK(cudaMemsetAsync(out.gpu_data, 0x22, out.w, b));
    Mat readback;
    consumer.record_clone(out, readback, opt);
    CHECK(owner.submit_and_wait() == 0 && consumer.submit_and_wait() == 0);
    // Warm the event pool as well as the pinned pool.
    cudaEvent_t event = dev->acquire_event();
    CHECK(event);
    dev->reclaim_event(event);
    const auto copy = [&](cudaStream_t s) {
        return s == b && cudaMemcpyAsync(out.gpu_data, input.gpu_data, input.w, cudaMemcpyDeviceToDevice, s) == cudaSuccess ? 0 : -1;
    };
    if (mode < 2)
    {
        CUDA_OK(cudaLaunchHostFunc(a, delay, nullptr));
        CUDA_OK(cudaMemsetAsync(input.gpu_data, 0x77, input.w, a));
        if (mode == 0)
        {
            CHECK(!consumer.wait_for(input));
            CHECK(!copy(b));
        }
        else
        {
            const CudaMat* aliases[] = {&input, &out, &input};
            CHECK(!consumer.submit(aliases, 3, copy));
        }
        consumer.record_clone(out, readback, opt);
    }
    else if (mode == 2)
    {
        // The original stream must observe a write submitted on another stream.
        CHECK(!consumer.submit(input, [&](cudaStream_t s) {
            if (cudaLaunchHostFunc(s, delay, nullptr) != cudaSuccess) return -1;
            return cudaMemsetAsync(input.gpu_data, 0x77, input.w, s) == cudaSuccess ? 0 : -1;
        }));
        owner.record_clone(input, readback, opt);
    }
    else
    {
        // Returning from record_clone must allow later writes on the owner stream.
        CUDA_OK(cudaMemsetAsync(input.gpu_data, 0x77, input.w, a));
        CUDA_OK(cudaLaunchHostFunc(b, delay, nullptr));
        if (mode == 3)
        {
            consumer.record_clone(input, out, opt);
            consumer.record_clone(out, readback, opt);
        }
        else
        {
            consumer.record_clone(input, readback, opt);
        }
        CUDA_OK(cudaMemsetAsync(input.gpu_data, 0x33, input.w, a));
    }
    if (mode == 2)
        CHECK(owner.submit_and_wait() == 0);
    CHECK(!consumer.submit_and_wait() && !owner.submit_and_wait());
    CHECK(!readback.empty() && readback.w == 4097);
    for (int i = 0; i < readback.w; ++i)
    {
        const unsigned v = ((const unsigned char*)readback.data)[i];
        if (v != 0x77)
        {
            std::fprintf(stderr, "mode=%d i=%d actual=%02x expected=77\n", mode, i, v);
            return false;
        }
    }
    return true;
}

static bool clone_layout()
{
    CudaCompute cmd(dev);
    const int shapes[][5] = {{1, 1, 1, 1, 1}, {1, 16, 1, 1, 1}, {2, 13, 7, 1, 1},
                             {3, 7, 5, 1, 5}, {3, 16, 3, 1, 4}, {4, 5, 3, 3, 7}, {4, 8, 8, 2, 3}};
    for (size_t bytes : {(size_t)1, (size_t)2, (size_t)4})
    {
        for (const auto& shape : shapes)
        {
            Mat src;
            const int w = shape[1], h = shape[2], d = shape[3], c = shape[4];
            if (shape[0] == 1) src.create(w, bytes);
            if (shape[0] == 2) src.create(w, h, bytes);
            if (shape[0] == 3) src.create(w, h, c, bytes);
            if (shape[0] == 4) src.create(w, h, d, c, bytes);
            CHECK(!src.empty());
            for (size_t i = 0; i < src.total() * bytes; i++)
                ((unsigned char*)src.data)[i] = (unsigned char)(19 + i * 31);
            Mat expected = src.clone();
            const Option opt = options();
            CudaMat x;
            cmd.record_clone(src, x, opt);
            CHECK(!x.empty() && x.dims == shape[0] && x.cstep * bytes % 16 == 0);
            CHECK(x.cstep == ((bytes * w * h * d + 15) & ~(size_t)15) / bytes && x.total() == x.cstep * c);
            CHECK(x.alloc_bytes >= x.total() * bytes);
            std::memset(src.data, 0, src.total() * bytes);
            CudaMat y = x;
            CHECK(y.gpu_data == x.gpu_data);
            cmd.record_clone(x, x, opt);
            CHECK(!x.empty() && y.gpu_data != x.gpu_data);
            Mat out, alias;
            cmd.record_clone(y, alias, opt);
            cmd.record_clone(x, out, opt);
            x.release();
            y.release();
            CHECK(!cmd.reset());
            CHECK(equal(out, expected) && equal(alias, expected));
        }
    }
    return true;
}

static bool precision_roundtrip()
{
    CudaCompute cmd(dev);
    for (int bits : {32, 16, 17})
    {
        const Option opt = options(bits);
        Mat input(7, 3, 5);
        for (int q = 0; q < 5; ++q)
        {
            float* p = input.channel(q);
            for (int i = 0; i < 21; i++) p[i] = (i - 7 + q) * .125f;
        }
        CudaMat x;
        Mat cast, raw;
        cmd.record_upload(input, x, opt);
        CHECK(x.elemsize == (bits == 32 ? 4 : 2));
        cmd.record_download(x, cast, opt);
        cmd.record_clone(x, raw, opt);
        CHECK(!cmd.submit_and_wait() && equal(input, cast));
        Mat ref;
        if (bits == 32) ref = input;
        if (bits == 16) cast_float32_to_float16(input, ref, opt);
        if (bits == 17) cast_float32_to_bfloat16(input, ref, opt);
        CHECK(equal(raw, ref));
    }
    return true;
}

static bool reset_error()
{
    CudaCompute cmd(dev);
    Mat src = values(19, 8);
    const Option opt = options();
    cudaStream_t before = nullptr, after = nullptr;
    CHECK(!cmd.get_stream(before));
    CudaMat x;
    cmd.record_clone(src, x, opt);
    Mat dst;
    cmd.record_clone(x, dst, opt);
    CHECK(cmd.submit(x, [](cudaStream_t) { return -81; }) == -81);
    CHECK(cmd.submit_and_wait() == -81 && equal(src, dst));
    CHECK(cmd.reset() == -81 && !cmd.get_stream(after) && before == after);
    cmd.record_clone(Mat(), x, opt);
    CHECK(x.empty() && cmd.reset() != 0 && !cmd.submit_and_wait());
    cmd.record_clone(src, x, opt);
    cmd.record_clone(x, dst, opt);
    CHECK(!cmd.reset() && equal(src, dst));
    return true;
}

static bool transfer()
{
    CudaTransfer transfer(dev);
    CudaCompute cmd(dev);
    Option opt = options();
    Mat src(3, 5, 7);
    for (int q = 0; q < src.c; q++)
    {
        float* p = src.channel(q);
        for (int i = 0; i < 15; i++) p[i] = (float)(100 * q + i);
    }
    Mat expected = src.clone();
    CudaMat flat, shaped;
    transfer.record_upload(src, shaped, opt, false);
    transfer.record_upload(src, flat, opt, true);
    CHECK(transfer.pending_upload_total() == 2 * 105 * 4);
    src.fill(-1.f);
    CHECK(!transfer.reset() && !transfer.pending_upload_total());
    Mat out, raw;
    cmd.record_clone(shaped, out, opt);
    cmd.record_clone(flat, raw, opt);
    CHECK(!cmd.submit_and_wait() && equal(expected, out) && raw.w == 105);
    for (int q = 0; q < expected.c; q++)
        CHECK(!std::memcmp(expected.channel(q).data, (const float*)raw.data + q * 15, 15 * sizeof(float)));
    transfer.record_upload(Mat(), flat, opt);
    CHECK(flat.empty() && transfer.reset() != 0 && !transfer.submit_and_wait());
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

static bool custom_handoff()
{
    CountedAllocator pool;
    CudaCompute a(dev), b(dev);
    Option opt = options(8);
    opt.blob_cudaallocator = &pool;
    CudaMat input;
    Mat initial(257, (size_t)1);
    std::memset(initial.data, 0x11, initial.w);
    a.record_clone(initial, input, opt);
    CHECK(!input.empty() && !a.reset());
    CudaMat alias(input);
    CHECK(a.submit(input, [&](cudaStream_t s) {
        if (cudaLaunchHostFunc(s, delay, nullptr) != cudaSuccess) return -1;
        return cudaMemsetAsync(input.gpu_data, 42, input.w, s) == cudaSuccess ? 0 : -1;
    }) == 0);
    Mat result;
    const CudaMat* aliases[] = {&input, &alias};
    CHECK(b.submit(aliases, 2, [&](cudaStream_t) {
        b.record_clone(alias, result, opt);
        return result.empty() ? -100 : 0;
    }) == 0);
    alias.release();
    input.release();
    CHECK(pool.outstanding == 1);
    CHECK(!b.reset() && pool.outstanding == 1 && !a.reset() && !pool.outstanding);
    CHECK(!result.empty());
    for (int i = 0; i < result.w; i++) CHECK(((unsigned char*)result.data)[i] == 42);

    CudaMat one(33, (size_t)1, &pool), two(33, (size_t)1, &pool);
    CHECK(!one.empty() && !two.empty());
    std::atomic<int> failures{0};
    const auto repeat = [&](CudaCompute& cmd, CudaMat& x, CudaMat& y) {
        const CudaMat* both[] = {&x, &y};
        for (int i = 0; i < 64; ++i)
            if (cmd.submit(both, 2, [&](cudaStream_t s) {
                if (cudaMemsetAsync(x.gpu_data, 0x31, x.w, s) != cudaSuccess) return -1;
                return cudaMemsetAsync(y.gpu_data, 0x31, y.w, s) == cudaSuccess ? 0 : -1;
            })) ++failures;
        if (cmd.reset()) ++failures;
    };
    std::thread t1(repeat, std::ref(a), std::ref(one), std::ref(two));
    std::thread t2(repeat, std::ref(b), std::ref(two), std::ref(one));
    t1.join();
    t2.join();
    CHECK(!failures);
    one.release();
    two.release();
    CHECK(!pool.outstanding);
    return true;
}

static bool multithread_pool()
{
    constexpr int workers = 6;
    std::atomic<int> failures{0};
    std::mutex mutex;
    std::vector<cudaStream_t> active;
    std::vector<std::thread> threads;
    for (int i = 0; i < workers; i++)
        threads.emplace_back([&, i]() {
            Option opt = options();
            for (int j = 0; j < 60; ++j)
            {
                CudaCompute cmd(dev);
                cudaStream_t s = nullptr;
                if (cmd.get_stream(s) || !s) { ++failures; return; }
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    if (std::find(active.begin(), active.end(), s) != active.end()) ++failures;
                    active.push_back(s);
                }
                Mat m = values(509 + j, i + j), result;
                CudaMat x, y;
                cmd.record_clone(m, x, opt);
                cmd.record_clone(x, y, opt);
                cmd.record_clone(y, result, opt);
                x.release();
                y.release();
                if (cmd.submit_and_wait() || !equal(result, m)) ++failures;
                std::lock_guard<std::mutex> lock(mutex);
                active.erase(std::find(active.begin(), active.end(), s));
            }
        });
    for (auto& t : threads) t.join();
    CHECK(!failures && active.empty());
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
        for (int i = 0; i < x.w; i++) y[i] = x[i] * -2.f;
        return 0;
    }
};

static Layer* host_layer(void*) { return new HostScale; }

static bool network(bool fallback)
{
    const char* model = fallback
        ? "7767517\n4 4\nInput source 0 1 x\nReLU first 1 1 x y 0=0.25\nHostScale scale 1 1 y z\nReLU second 1 1 z out 0=0.125\n"
        : "7767517\n4 4\nInput source 0 1 x\nReLU first 1 1 x y 0=0.25\nAbsVal abs 1 1 y z\nReLU second 1 1 z out 0=0.125\n";
    for (int bits : {32, 16, 17})
    {
        for (bool light : {false, true})
        {
            Net cpu, gpu;
            cpu.opt = options();
            cpu.opt.use_cuda = false;
            gpu.opt = options(bits);
            cpu.opt.lightmode = gpu.opt.lightmode = light;
            DataReader weights;
            for (Net* n : {&cpu, &gpu})
            {
                CHECK(!n->register_custom_layer("HostScale", host_layer));
                CHECK(!n->load_param_mem(model) && !n->load_model(weights));
            }
            CHECK(gpu.layers()[1]->support_cuda && gpu.layers()[3]->support_cuda);
            CHECK(gpu.layers()[2]->support_cuda != fallback);
            CudaCompute a(dev), b(dev);
            cudaStream_t sa = nullptr, sb = nullptr;
            CHECK(!a.get_stream(sa) && !b.get_stream(sb) && sa != sb);
            for (int i = 0; i < 2; i++)
            {
                Mat src = values(257 + 2 * i, 19 + i), expected;
                Extractor reference = cpu.create_extractor();
                CHECK(!reference.input("x", src) && !reference.extract("out", expected));
                CudaMat x, y;
                {
                    Extractor ex = gpu.create_extractor();
                    if (i == 0)
                    {
                        CHECK(!ex.input("x", src));
                    }
                    else
                    {
                        b.record_upload(src, x, gpu.opt);
                        CHECK(!x.empty() && !ex.input("x", x));
                    }
                    CHECK(!ex.extract("out", y, a) && !y.empty());
                    CHECK(y.elemsize == (bits == 32 ? 4u : 2u));
                    CudaMat cached;
                    CHECK(!ex.extract("out", cached, b) && !cached.empty());
                    Mat reread;
                    b.record_download(cached, reread, gpu.opt);
                    CHECK(!b.submit_and_wait() && equal(expected, reread));
                }
                Mat output;
                a.record_download(y, output, gpu.opt);
                CHECK(!a.submit_and_wait() && equal(expected, output));
                CHECK(!a.reset() && !b.reset());
                Extractor host = gpu.create_extractor();
                Mat direct;
                CHECK(!host.input("x", src) && !host.extract("out", direct) && equal(expected, direct));
                if (bits != 32)
                {
                    Mat raw;
                    CHECK(!host.extract("out", raw, 1) && raw.elemsize == 2u);
                    CHECK(!host.extract("out", direct) && equal(expected, direct));
                }
            }
        }
    }
    return true;
}


static bool external(bool manual_allocator)
{
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        CudaCompute cmd(dev);
        CudaBlobAllocator allocator(dev, stream);
        const Option opt = options(8);
        CudaMat input(513, (size_t)1, &allocator), copy;
        Mat readback;
        CHECK(!input.empty());
        CUDA_OK(cudaMemsetAsync(input.gpu_data, 0x11, input.w, stream));
        CUDA_OK(cudaStreamSynchronize(stream));
        cmd.record_clone(input, readback, opt);
        CHECK(!cmd.reset());
        CUDA_OK(cudaLaunchHostFunc(stream, delay, nullptr));
        CUDA_OK(cudaMemsetAsync(input.gpu_data, 0x77, input.w, stream));
        if (manual_allocator)
        {
            cmd.record_clone(input, copy, opt);
            cmd.record_clone(copy, readback, opt);
        }
        else
        {
            cmd.record_clone(input, readback, opt);
        }
        CHECK(!cmd.submit_and_wait());
        CUDA_OK(cudaStreamSynchronize(stream));
        input.release();
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamDestroy(stream));
        CHECK(!readback.empty());
        for (int i = 0; i < readback.w; ++i)
            CHECK(((unsigned char*)readback.data)[i] == 0x77);
    }
    return true;
}

static bool argmax_padding()
{
    Option opt = options();
    std::unique_ptr<Layer> cpu(create_layer_naive("ArgMax"));
    std::unique_ptr<Layer> gpu(create_layer_cuda("ArgMax"));
    CHECK(cpu && gpu && gpu->support_cuda);
    gpu->cudadev = dev;
    ParamDict pd;
    pd.set(0, 0); pd.set(1, 1);
    CHECK(!gpu->load_param(pd) && !cpu->load_param(pd));
    Mat x(1);
    CudaCompute cmd(dev);
    for (int i : {-1, 0, 1})
    {
        x.fill((float)i);
        x[0] = 0.f;
        for (size_t pad = 1; pad < x.total(); ++pad)
            ((float*)x.data)[pad] = (float)i;
        Mat ref, actual;
        CudaMat input, output;
        CHECK(!cpu->forward(x, ref, opt));
        opt.blob_cudaallocator = cmd.blob_allocator();
        cmd.record_clone(x, input, opt);
        CHECK(!input.empty() && !gpu->forward(input, output, cmd, opt));
        cmd.record_clone(output, actual, opt);
        CHECK(!cmd.submit_and_wait() && !actual.empty());
        std::printf("ArgMax width=%d total=%zu padding=%d CPU=%g CUDA=%g\n", x.w, x.total(), i, ref[0], actual[0]);
        CHECK(actual[0] == 0.f && (i >= 0 || equal(ref, actual)));
    }
    return true;
}


static bool raw_handoff()
{
    CudaMat x(257, (size_t)1);
    CudaCompute a(dev), b(dev);
    Option opt = options(8);
    Mat y;
    CHECK(!x.empty() && !x.allocator);
    CHECK(!a.submit(x, [&](cudaStream_t s) {
        return cudaMemsetAsync(x.gpu_data, 0x12, x.w, s) == cudaSuccess ? 0 : -1;
    }));
    CHECK(!a.submit_and_wait());
    b.record_clone(x, y, opt);
    CHECK(!b.reset());
    CHECK(!a.submit(x, [&](cudaStream_t s) {
        if (cudaLaunchHostFunc(s, delay, nullptr) != cudaSuccess) return -1;
        return cudaMemsetAsync(x.gpu_data, 0x77, x.w, s) == cudaSuccess ? 0 : -1;
    }));
    b.record_clone(x, y, opt);
    x.release();
    CHECK(!b.submit_and_wait() && !a.submit_and_wait() && !y.empty());
    for (int i = 0; i < y.w; ++i) CHECK(((unsigned char*)y.data)[i] == 0x77);
    return true;
}

static bool borrowed()
{
    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        CudaBlobAllocator allocator(dev, stream);
        CHECK(allocator.stream() == stream);
        Option opt = options();
        Net net;
        net.opt = opt;
        DataReader weights;
        CHECK(!net.load_param_mem("7767517\n2 2\nInput source 0 1 x\nReLU relu 1 1 x out 0=0.25\n"));
        CHECK(!net.load_model(weights) && net.layers()[1]->support_cuda);
        Mat input = values(513, 5), expected = input.clone();
        for (int i = 0; i < expected.w; ++i)
            if (expected[i] < 0) expected[i] *= .25f;
        CudaMat out;
        {
            CudaCompute cmd(allocator);
            cudaStream_t actual = nullptr;
            CHECK(!cmd.get_stream(actual) && stream == actual && cmd.blob_allocator() == &allocator);
            Extractor ex = net.create_extractor();
            CHECK(!ex.input("x", input) && !ex.extract("out", out, cmd));
            CHECK(out.allocator == &allocator);
        }
        // The external stream and result both outlive the command.
        CUDA_OK(cudaStreamQuery(stream));
        CudaCompute peer(dev);
        Mat output;
        peer.record_clone(out, output, opt);
        CHECK(!peer.submit_and_wait() && equal(expected, output));
    }
    CUDA_OK(cudaStreamSynchronize(stream));
    CUDA_OK(cudaStreamDestroy(stream));
    for (cudaStream_t s : {cudaStreamLegacy, cudaStreamPerThread, (cudaStream_t)nullptr})
    {
        CudaBlobAllocator invalid(dev, s);
        CudaCompute bad(invalid);
        cudaStream_t out = nullptr;
        CHECK(bad.get_stream(out) != 0 && !out && bad.reset() != 0);
        CHECK(bad.get_stream(out) != 0 && !out);
    }
    return true;
}

static bool query()
{
    CudaCompute cmd(dev);
    bool done = false;
    CHECK(!cmd.query(done) && done);
    cudaStream_t s = nullptr;
    CHECK(!cmd.get_stream(s) && s);
    Option opt = options();
    Mat x = values(177, 2), result;
    CudaMat gpu;
    cmd.record_clone(x, gpu, opt);
    cmd.record_clone(gpu, result, opt);
    CHECK(!cmd.reset() && equal(x, result));
    CHECK(!cmd.get_stream(s));
    CUDA_OK(cudaLaunchHostFunc(s, delay, nullptr));
    cmd.record_clone(x, gpu, opt);
    cmd.record_clone(gpu, result, opt);
    CHECK(!cmd.query(done) && !done);
    CUDA_OK(cudaGetLastError());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!done && std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::yield();
        CHECK(!cmd.query(done));
    }
    CHECK(done && equal(result, x));
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaLaunchHostFunc(s, delay, nullptr));
    CHECK(!cmd.query(done) && !done);
    CHECK(!cmd.submit_and_wait() && !cmd.query(done) && done);
    return true;
}

// Two host threads submit work to different commands while sharing a third stream's buffer.
// A later reader must not overtake a writer between enqueue and its return event.
static bool concurrent_handoff(int route)
{
    CudaCompute owner(dev), writer(dev), reader(dev);
    Option opt = options(8);
    CudaMat x(4097, (size_t)1, owner.blob_allocator());
    CudaMat out(4097, (size_t)1, reader.blob_allocator());
    cudaStream_t a = nullptr, b = nullptr, c = nullptr;
    CHECK(!owner.get_stream(a) && !writer.get_stream(b) && !reader.get_stream(c));
    CHECK(!x.empty() && !out.empty() && a != b && a != c && b != c);
    CUDA_OK(cudaMemsetAsync(x.gpu_data, 17, x.w, a));
    Mat actual;
    reader.record_clone(out, actual, opt);
    CHECK(!reader.submit_and_wait() && !owner.submit_and_wait());
    CudaMat alias(x);
    std::atomic<bool> entered{false};
    int writer_status = -1;
    std::thread producer([&]() {
        writer_status = writer.submit(x, [&](cudaStream_t s) {
            if (cudaLaunchHostFunc(s, delay, nullptr) != cudaSuccess) return -1;
            if (cudaMemsetAsync(x.gpu_data, 119, x.w, s) != cudaSuccess) return -1;
            entered.store(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            return 0;
        });
        entered.store(true);
    });
    while (!entered.load()) std::this_thread::yield();
    int ret = 0;
    if (route == 0)
    {
        ret = reader.submit(alias, [&](cudaStream_t s) {
            return cudaMemcpyAsync(out.gpu_data, x.gpu_data, x.w, cudaMemcpyDeviceToDevice, s) == cudaSuccess ? 0 : -1;
        });
        reader.record_clone(out, actual, opt);
    }
    else if (route == 1)
    {
        reader.record_clone(alias, actual, opt);
    }
    else
    {
        owner.record_clone(alias, actual, opt);
    }
    producer.join();
    CHECK(!ret && !writer_status && !reader.submit_and_wait() && !owner.submit_and_wait() && !writer.submit_and_wait());
    CHECK(!actual.empty() && actual.w == x.w);
    for (int i = 0; i < actual.w; ++i)
        CHECK(((unsigned char*)actual.data)[i] == 119);
    return true;
}

// Borrow the input from the extractor's own stream. Its producer has queued a write,
// but the reverse event is not attached to the owner until the callback returns.
static bool extractor_handoff(bool light)
{
    Net gpu;
    gpu.opt = options();
    gpu.opt.lightmode = light;
    DataReader weights;
    CHECK(!gpu.load_param_mem("7767517\n2 2\nInput source 0 1 x\nReLU first 1 1 x out 0=0.25\n"));
    CHECK(!gpu.load_model(weights) && gpu.layers()[1]->support_cuda);

    CudaCompute owner(dev), writer(dev);
    CudaMat x, newer, out;
    Mat initial = values(4097, 7);
    Mat updated = values(4097, 43);
    Mat expected = updated.clone();
    for (int i = 0; i < expected.w; i++)
        if (expected[i] < 0.f) expected[i] *= 0.25f;
    owner.record_clone(initial, x, gpu.opt);
    writer.record_clone(updated, newer, gpu.opt);
    CHECK(!x.empty() && !newer.empty() && !writer.submit_and_wait() && !owner.submit_and_wait());

    auto extract = [&](Mat& actual) -> int {
        Extractor ex = gpu.create_extractor();
        if (ex.input("x", x) || ex.extract("out", out, owner) || out.empty()) return -1;
        owner.record_clone(out, actual, gpu.opt);
        return owner.submit_and_wait();
    };
    Mat actual;
    CHECK(!extract(actual) && !equal(actual, expected));
    std::atomic<bool> entered{false};
    int writer_status = -1;
    std::thread producer([&]() {
        writer_status = writer.submit(x, [&](cudaStream_t stream) {
            if (cudaLaunchHostFunc(stream, delay, nullptr) != cudaSuccess) return -1;
            if (cudaMemcpyAsync(x.gpu_data, newer.gpu_data, updated.w * 4u, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return -1;
            entered.store(true);
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            return 0;
        });
        entered.store(true);
    });
    while (!entered.load()) std::this_thread::yield();
    int ret = extract(actual);
    producer.join();
    CHECK(!ret && !writer_status && !writer.submit_and_wait());
    CHECK(equal(actual, expected));
    return true;
}

static bool grouped_handoff()
{
    CudaCompute a(dev), b(dev), consumer(dev);
    cudaStream_t first = nullptr, second = nullptr, active = nullptr;
    CHECK(!a.get_stream(first) && !b.get_stream(second) && !consumer.get_stream(active));
    CHECK(first != second && first != active && second != active);
    const int count = 16, width = 1031;
    CudaMat inputs[count], result(width * count, (size_t)1u, consumer.blob_allocator());
    CHECK(!result.empty());
    const CudaMat* all[count + 4] = {};
    for (int i = 0; i < count; i++)
    {
        CudaCompute& owner = i % 2 ? b : a;
        inputs[i].create(width, (size_t)1u, owner.blob_allocator());
        CHECK(!inputs[i].empty());
        CUDA_OK(cudaMemsetAsync(inputs[i].gpu_data, 19 + i, width, i % 2 ? second : first));
        all[i] = &inputs[i];
    }
    CudaMat alias = inputs[0];
    all[count] = &alias;
    all[count + 1] = &inputs[1];
    all[count + 2] = &result;
    CHECK(!consumer.submit(all, count + 4, [&](cudaStream_t stream) {
        if (stream != active || cudaLaunchHostFunc(stream, delay, nullptr) != cudaSuccess) return -1;
        for (int i = 0; i < count; i++)
        {
            if (cudaMemcpyAsync((unsigned char*)result.gpu_data + width * i, inputs[i].gpu_data,
                                width, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
                return -1;
        }
        return 0;
    }));
    // No host wait between the grouped read and a destructive update on each producer.
    for (int i = 0; i < count; i++)
    {
        CUDA_OK(cudaMemsetAsync(inputs[i].gpu_data, 0, width, i % 2 ? second : first));
        inputs[i].release();
    }
    alias.release();
    Mat actual;
    consumer.record_clone(result, actual, options(8));
    CHECK(!consumer.submit_and_wait() && !a.submit_and_wait() && !b.submit_and_wait());
    CHECK(!actual.empty() && actual.elemsize == 1 && actual.w == width * count);
    for (int i = 0; i < count * width; i++)
        CHECK(((unsigned char*)actual.data)[i] == 19 + i / width);
    return true;
}

static int peer()
{
    // Copy on the consumer's device without a host wait between the two commands.
    for (int i = 0; i < get_gpu_count_cuda(); ++i)
    {
        const CudaDevice* consumer = get_gpu_device_cuda(i);
        if (!consumer || !consumer->is_valid()) continue;
        for (int j : consumer->info.peer_access())
        {
            const CudaDevice* producer = get_gpu_device_cuda(j);
            if (i == j || !producer || !producer->info.support_memory_pool()) continue;
            CudaCompute a(producer), b(consumer);
            Option src_opt = options(), dst_opt = options();
            src_opt.cuda_device_index = j;
            dst_opt.cuda_device_index = i;
            Mat input = values(65537, 19), output;
            CudaMat source, copied;
            a.record_clone(input, source, src_opt);
            if (source.empty()) return 1;
            dst_opt.use_p2p = false;
            b.record_clone(source, copied, dst_opt);
            if (!copied.empty() || !b.reset()) return 1;
            dst_opt.use_p2p = true;
            b.record_clone(source, copied, dst_opt);
            if (copied.empty()) return 1;
            source.release();
            b.record_clone(copied, output, dst_opt);
            if (b.submit_and_wait() || a.submit_and_wait() || !equal(input, output)) return 1;
            std::printf("peer device %d -> %d PASS\n", j, i);
            return 0;
        }
    }
    std::printf("peer SKIP no supported pair of CUDA devices\n");
    return 77;
}

static bool allocator_roles()
{
    CudaCompute cmd(dev), other(dev);
    CudaWeightAllocator weight(dev);
    CudaStagingAllocator staging(dev);
    CudaWeightStagingAllocator weight_staging(dev);
    CountedAllocator custom;
    CHECK(cmd.blob_allocator() && cmd.blob_allocator()->type == CudaAllocator::Blob);
    CHECK(weight.type == CudaAllocator::Weight && staging.type == CudaAllocator::Staging);
    CHECK(weight_staging.type == CudaAllocator::WeightStaging && custom.type == CudaAllocator::Custom);
    Mat host = values(33, 5);
    CudaMat output;
    Option opt = options();
    CudaAllocator* invalid[] = {&weight, &staging, &weight_staging, other.blob_allocator()};
    for (CudaAllocator* allocator : invalid)
    {
        opt.blob_cudaallocator = allocator;
        cmd.record_clone(host, output, opt);
        CHECK(output.empty() && cmd.reset() != 0);
    }
    CudaMat pinned(33, (size_t)4, &staging);
    Mat dst;
    CHECK(!pinned.empty());
    cmd.record_clone(pinned, dst, opt);
    CHECK(dst.empty() && cmd.reset() != 0);
    CudaTransfer transfer(dev);
    opt.blob_cudaallocator = cmd.blob_allocator();
    transfer.record_upload(host, output, opt, false);
    CHECK(output.empty() && transfer.reset() != 0);
    return true;
}

static bool transfer_handoff()
{
    std::unique_ptr<CudaTransfer> upload;
    {
        CudaDevice local(dev->info.device_index());
        upload.reset(new CudaTransfer(&local));
    }
    CudaCompute compute(dev);
    Option opt = options();
    Mat input = values(1048583, 9), actual;
    CudaMat src;
    bool done = false;
    CHECK(!upload->query(done) && done);
    upload->record_upload(input, src, opt, false);
    CHECK(!src.empty() && upload->pending_upload_total() == input.elemsize * input.w);
    compute.record_clone(src, actual, opt);
    src.release();
    CHECK(!compute.submit_and_wait() && equal(input, actual));
    CHECK(!upload->query(done) && done && !upload->pending_upload_total());
    CHECK(!upload->reset());
    return true;
}

static bool weight_handoff()
{
    CudaWeightAllocator weights(dev);
    CudaCompute reader(dev), second(dev);
    CudaTransfer upload(dev);
    Option keep = options(), load = keep;
    load.blob_cudaallocator = &weights;
    Mat src = values(131079, 17), warm, out, again;
    CudaMat tmp, original, next;
    // Reserve the compute lanes and warm their staging pools first.
    CHECK(reader.blob_allocator() && second.blob_allocator());
    reader.record_clone(src, tmp, keep);
    reader.record_clone(tmp, warm, keep);
    CHECK(!reader.submit_and_wait() && equal(src, warm));
    // The pool reuses the last returned stream. Keep its handle only to inject
    // a delay after the first upload has warmed the device and pinned slabs.
    cudaStream_t writer = dev->acquire_stream();
    CHECK(writer);
    dev->reclaim_stream(writer);
    upload.record_upload(src, original, load, false);
    CHECK(!original.empty() && !upload.submit_and_wait());
    CUDA_OK(cudaLaunchHostFunc(writer, delay, nullptr));
    upload.record_upload(src, original, load, false);
    CHECK(!original.empty() && original.allocator == &weights);
    CudaMat alias = original;
    original.release();
    CudaMat local;
    reader.record_clone(alias, local, keep);
    reader.record_clone(local, out, keep);
    CHECK(!reader.submit_and_wait() && equal(src, out));
    bool done = false;
    CHECK(!upload.query(done) && done);
    // A second batch may use the same transfer command and stream. The previous
    // weight remains readable after its own upload batch has been retired.
    const Mat src2 = values(131079, 55);
    upload.record_upload(src2, next, load, false);
    CHECK(!next.empty() && !second.wait_for(next));
    second.record_clone(next, again, keep);
    reader.record_clone(alias, warm, keep);
    CHECK(!second.submit_and_wait() && !reader.submit_and_wait() && !upload.reset());
    CHECK(equal(src2, again) && equal(src, warm));
    return true;
}

static bool throwing_submit()
{
    CudaCompute a(dev), b(dev);
    Option opt = options(8);
    CudaMat src(65, (size_t)1, a.blob_allocator());
    CHECK(!src.empty());
    bool caught = false;
    try
    {
        b.submit(src, [&](cudaStream_t s) -> int {
            if (cudaMemsetAsync(src.gpu_data, 71, src.w, s) != cudaSuccess) return -1;
            throw std::runtime_error("submit");
        });
    }
    catch (const std::runtime_error&)
    {
        caught = true;
    }
    CHECK(caught);
    Mat out;
    a.record_clone(src, out, opt);
    CHECK(!a.submit_and_wait() && !out.empty() && b.reset() != 0);
    CHECK(!b.submit(src, [](cudaStream_t) { return 0; }) && !b.submit_and_wait());
    for (int i = 0; i < out.w; ++i) CHECK(((unsigned char*)out.data)[i] == 71);
    return true;
}

static bool dynamic_crop()
{
    std::unique_ptr<Layer> gpu(create_layer_cuda("Crop")), cpu(create_layer_naive("Crop"));
    CHECK(gpu && cpu && gpu->support_cuda);
    gpu->cudadev = dev;
    Option opt = options();
    CudaCompute cmd(dev), other(dev);
    opt.blob_cudaallocator = opt.workspace_cudaallocator = cmd.blob_allocator();
    ParamDict pd;
    pd.set(0, -233);
    CHECK(!cpu->load_param(pd) && !gpu->load_param(pd));
    std::vector<Mat> host(2), expected(1);
    std::vector<CudaMat> inputs(2), outputs(1);
    host[0] = values(2051, 27);
    host[1].create(4);
    int* crop = (int*)host[1].data;
    crop[0] = 5;
    crop[1] = 0;
    crop[2] = 0;
    crop[3] = 237;
    for (size_t i = 0; i < inputs.size(); ++i)
        cmd.record_clone(host[i], inputs[i], opt);
    CHECK(!gpu->forward(inputs, outputs, cmd, opt) && !cmd.submit_and_wait());
    CHECK(outputs[0].w == 237);
    crop[0] = 41;
    cmd.record_clone(host[1], inputs[1], opt);
    CHECK(!cpu->forward(host, expected, options()));
    cudaStream_t independent = nullptr;
    CHECK(!other.get_stream(independent) && independent);
    CUDA_OK(cudaLaunchHostFunc(independent, delay, nullptr));
    CHECK(!gpu->forward(inputs, outputs, cmd, opt));
    bool done = true;
    CHECK(!other.query(done) && !done);
    Mat actual;
    cmd.record_clone(outputs[0], actual, opt);
    CHECK(!cmd.submit_and_wait() && !other.submit_and_wait());
    CHECK(equal(expected[0], actual) && actual.w == 237);
    return true;
}

static bool storage()
{
    CudaCompute cmd(dev);
    CudaAllocator* pool = cmd.blob_allocator();
    CHECK(pool);
    for (size_t elem : {(size_t)1, (size_t)2, (size_t)4})
    {
        for (int w : {3, 16})
        {
            for (CudaAllocator* allocator : {pool, (CudaAllocator*)nullptr})
            {
                CudaMat a;
                a.create(w, 5, 3, 7, elem, allocator);
                size_t channel = ((w * 5 * 3 * elem + 15) & ~(size_t)15) / elem;
                CHECK(!a.empty() && a.dims == 4 && a.cstep == channel && a.total() == channel * 7);
                CHECK(a.alloc_bytes == channel * 7 * elem && a.refcount && *a.refcount == 1);
                void* previous = a.gpu_data;
                a.create(w, 5, 3, 7, elem, allocator);
                CHECK(a.gpu_data == previous);
                CudaMat alias(a);
                CHECK(alias.refcount == a.refcount && *alias.refcount == 2);
                CHECK(!cmd.submit(alias, [&](cudaStream_t stream) {
                    return (int)cudaMemsetAsync(alias.gpu_data, 0x55, alias.alloc_bytes, stream);
                }));
                a.create_like(alias, allocator);
                CHECK(!a.empty() && a.gpu_data != previous && *alias.refcount == 1);
                CudaMat moved(std::move(alias));
                CHECK(alias.empty() && moved.gpu_data == previous && moved.total() == channel * 7);
                Mat host;
                cmd.record_clone(moved, host, options());
                moved.release();
                a.release();
                CHECK(!cmd.submit_and_wait() && !host.empty());
                for (int q = 0; q < host.c; ++q)
                {
                    const unsigned char* data = (const unsigned char*)host.data + q * host.cstep * elem;
                    for (size_t j = 0; j < w * 5 * 3 * elem; ++j) CHECK(data[j] == 0x55);
                }
            }
        }
    }
    return true;
}

static bool reset_query()
{
    CudaCompute cmd(dev);
    cudaStream_t stream = nullptr;
    CHECK(!cmd.get_stream(stream) && stream);
    CHECK(!cmd.reset());
    CUDA_OK(cudaLaunchHostFunc(stream, delay, nullptr));
    bool complete = true;
    CHECK(!cmd.query(complete) && !complete);
    CHECK(!cmd.submit_and_wait());
    CUDA_OK(cudaStreamQuery(stream));
    CudaBlobAllocator* allocator = static_cast<CudaBlobAllocator*>(cmd.blob_allocator());
    CHECK(allocator && allocator->stream() == stream && !cmd.submit_and_wait());
    CUDA_OK(cudaLaunchHostFunc(allocator->stream(), delay, nullptr));
    CHECK(!cmd.query(complete) && !complete);
    CHECK(!cmd.reset());
    return true;
}

static bool wait_lifetime()
{
    CountedAllocator pool;
    CudaCompute a(dev), b(dev);
    Option opt = options();
    opt.blob_cudaallocator = &pool;
    CudaMat x;
    a.record_clone(values(19, 1), x, opt);
    CHECK(!x.empty() && !a.reset() && pool.outstanding == 1);
    CHECK(!b.wait_for(x) && !b.wait_for(x));
    x.release();
    CHECK(pool.outstanding == 1);
    CHECK(!b.submit_and_wait() && pool.outstanding == 0);
    return true;
}

static bool nested_copy()
{
    CudaCompute a(dev), b(dev);
    Option opt = options();
    Mat src = values(37, 23), result;
    CudaMat input, local;
    a.record_clone(src, input, opt);
    b.record_clone(src, local, opt);
    CHECK(!input.empty() && !local.empty());
    CHECK(b.submit(local, [&](cudaStream_t) {
        b.record_clone(input, result, opt);
        return 0;
    }) != 0);
    CHECK(result.empty() && b.reset() != 0);
    CHECK(!b.submit(input, [&](cudaStream_t) {
        b.record_clone(input, result, opt);
        return 0;
    }));
    CHECK(!b.submit_and_wait() && equal(src, result));
    return true;
}

static bool nested()
{
    CudaCompute a(dev), b(dev);
    CudaMat x(257, (size_t)1, a.blob_allocator()), y(257, (size_t)1, b.blob_allocator());
    CHECK(!x.empty() && !y.empty());
    bool executed = false;
    const int ret = b.submit(y, [&](cudaStream_t) {
        return b.submit(x, [&](cudaStream_t) { executed = true; return 0; });
    });
    CHECK(ret != 0 && !executed && b.reset() != 0);
    const CudaMat* inputs[] = {&x, &y};
    CHECK(!b.submit(inputs, 2, [&](cudaStream_t) {
        if (b.wait_for(x)) return -1;
        return b.submit(x, [&](cudaStream_t) { executed = true; return 0; });
    }));
    CHECK(executed && !b.submit_and_wait());
    return true;
}

static bool queued_uploads()
{
    CudaCompute cmd(dev);
    const Option opt = options(8);
    const int width = 263;
    const int count = 617;
    CudaMat x(width, (size_t)1, cmd.blob_allocator());
    CudaMat history(width * count, (size_t)1, cmd.blob_allocator());
    CHECK(!x.empty() && !history.empty());

    for (int pass = 0; pass < 2; ++pass)
    {
        cudaStream_t stream = nullptr;
        CHECK(!cmd.get_stream(stream) && stream);
        // Give the host time to enqueue more than one batch before the first copy can finish.
        if (!pass) CUDA_OK(cudaLaunchHostFunc(stream, delay, nullptr));
        Mat expected(width * count, (size_t)1, 1), observed;
        Mat input(width, (size_t)1, 1);
        std::vector<Mat> extra((count + 6) / 7), reference(extra.size());
        CHECK(!expected.empty() && !input.empty());
        for (int i = 0; i < count; ++i)
        {
            for (int k = 0; k < width; ++k)
                ((unsigned char*)input.data)[k] = (unsigned char)(pass * 37 + i * 83 + k * 11);
            std::memcpy((unsigned char*)expected.data + i * width, input.data, width);
            CHECK(!cmd.record_upload_into(input, x, opt));
            std::memset(input.data, 0xee, width);
            CUDA_OK(cudaGetLastError());
            CUDA_OK(cudaMemcpyAsync((unsigned char*)history.gpu_data + i * width, x.gpu_data, width, cudaMemcpyDeviceToDevice, stream));

            if (i % 7 == 0)
            {
                // Interleave other element sizes and channel strides in the same staging block.
                const int index = i / 7;
                Mat other(3 + index % 9, 5, 3, (size_t)1 << (index % 3), 1);
                CHECK(!other.empty());
                for (size_t k = 0; k < other.total() * other.elemsize; ++k)
                    ((unsigned char*)other.data)[k] = (unsigned char)(i + k * 31);
                reference[index] = other.clone();
                CHECK(!reference[index].empty());
                CudaMat tmp;
                cmd.record_clone(other, tmp, opt);
                CHECK(!tmp.empty());
                std::memset(other.data, 0xa5, other.total() * other.elemsize);
                cmd.record_clone(tmp, extra[index], opt);
            }
        }
        cmd.record_clone(history, observed, opt);
        if (pass == 0)
        {
            CHECK(!cmd.submit_and_wait());
        }
        else
        {
            bool done = false;
            const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            do
            {
                CHECK(!cmd.query(done));
                if (!done) std::this_thread::yield();
            } while (!done && std::chrono::steady_clock::now() < until);
            CHECK(done);
        }
        CHECK(equal(expected, observed));
        for (size_t i = 0; i < extra.size(); ++i)
            CHECK(equal(reference[i], extra[i]));
    }

    Mat final_input(width, (size_t)1, 1);
    CHECK(!final_input.empty());
    std::memset(final_input.data, 127, width);
    for (int i = 0; i < 540; ++i) CHECK(!cmd.record_upload_into(final_input, x, opt));
    CHECK(cmd.record_upload_into(Mat(width - 1, (size_t)1, 1), x, opt) != 0);
    CHECK(cmd.reset() != 0);
    Mat after;
    cmd.record_clone(x, after, opt);
    CHECK(!cmd.submit_and_wait() && equal(final_input, after));
    return true;
}

static bool release_after_upload()
{
    CudaCompute cmd(dev);
    const Option opt = options();
    std::vector<Mat> copies(40);
    for (int i = 0; i < 40; ++i)
    {
        Mat input = values(91 + i, i);
        CudaMat dst;
        cmd.record_clone(input, dst, opt);
        CHECK(!dst.empty() && *dst.refcount == 1);
        cmd.record_clone(dst, copies[i], opt);
        dst.release();
    }
    CHECK(!cmd.submit_and_wait());
    for (int i = 0; i < 40; ++i) CHECK(equal(copies[i], values(91 + i, i)));
    return true;
}

static bool interleave()
{
    std::unique_ptr<Layer> gpu(create_layer_cuda("ReLU"));
    std::unique_ptr<Layer> cpu(create_layer_naive("ReLU"));
    CHECK(gpu && cpu && gpu->support_cuda && gpu->support_inplace);
    gpu->cudadev = dev;
    ParamDict pd;
    pd.set(0, .125f);
    CHECK(!gpu->load_param(pd) && !cpu->load_param(pd));
    CudaCompute first(dev), second(dev);
    CudaCompute* cmds[] = {&first, &second};
    cudaStream_t streams[2] = {};
    CudaMat x[2], y[2], z[2];
    Mat expected[2], actual[2], inplace[2];
    Option opt[] = {options(), options()};
    for (int i = 0; i < 2; ++i)
    {
        CHECK(!cmds[i]->get_stream(streams[i]) && streams[i]);
        opt[i].blob_cudaallocator = opt[i].workspace_cudaallocator = cmds[i]->blob_allocator();
        expected[i] = values(1025, 11 + i * 3);
        cmds[i]->record_clone(expected[i], x[i], opt[i]);
        CHECK(!x[i].empty() && !cpu->forward_inplace(expected[i], options()));
    }
    CHECK(streams[0] != streams[1] && x[0].gpu_data != x[1].gpu_data);
    for (int i = 0; i < 2; i++)
    {
        std::printf("TRACE command=%d stream=%p input=%p\n", i, (void*)streams[i], x[i].gpu_data);
        CHECK(!gpu->forward(x[i], y[i], *cmds[i], opt[i]));
    }
    for (int i = 0; i < 2; i++)
    {
        CHECK(!gpu->forward_inplace(x[i], *cmds[i], opt[i]));
        cmds[i]->record_clone(y[i], z[i], opt[i]);
        cmds[i]->record_clone(z[i], actual[i], opt[i]);
        cmds[i]->record_clone(x[i], inplace[i], opt[i]);
    }
    for (int i : {1, 0})
    {
        CHECK(!cmds[i]->submit_and_wait());
        CHECK(equal(actual[i], expected[i]) && equal(inplace[i], expected[i]));
    }
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    dev = get_gpu_device_cuda();
    if (!dev || !dev->is_valid()) return 2;
    std::printf("GPU %s device=%d memory_pool=%d\n", dev->info.device_name(), dev->info.device_index(), dev->info.support_memory_pool());
    if (argc == 2 && !std::strcmp(argv[1], "peer")) return peer();
    int runs = 0, failures = 0;
    auto run = [&](const char* name, auto test) {
        if (argc > 1 && std::strcmp(name, argv[1])) return;
        ++runs;
        const bool pass = test();
        std::printf("%s %s\n", name, pass ? "PASS" : "FAIL");
        std::fflush(stdout);
        if (!pass) ++failures;
    };
    run("pool", unique_streams);
    run("wait", []() { return handoff(0); });
    run("submit", []() { return handoff(1); });
    run("writeback", []() { return handoff(2); });
    run("clone", []() { return handoff(3); });
    run("readback", []() { return handoff(4); });
    run("layout", clone_layout);
    run("precision", precision_roundtrip);
    run("reset", reset_error);
    run("transfer", transfer);
    run("custom", custom_handoff);
    run("threads", multithread_pool);
    run("external-copy", []() { return external(true); });
    run("external-read", []() { return external(false); });
    run("argmax-padding", argmax_padding);
    run("raw", raw_handoff);
    run("borrowed", borrowed);
    run("query", query);
    run("nested", nested);
    run("nested-copy", nested_copy);
    run("reset-query", reset_query);
    run("wait-lifetime", wait_lifetime);
    run("dynamic-crop", dynamic_crop);
    run("storage", storage);
    run("allocator-roles", allocator_roles);
    run("transfer-handoff", transfer_handoff);
    run("weight-handoff", weight_handoff);
    run("throw-submit", throwing_submit);
    run("shared-submit", []() { return concurrent_handoff(0); });
    run("shared-read", []() { return concurrent_handoff(1); });
    run("owner-read", []() { return concurrent_handoff(2); });
    run("grouped-handoff", grouped_handoff);
    run("owner-forward", []() { return extractor_handoff(false); });
    run("owner-inplace", []() { return extractor_handoff(true); });
    run("upload-lifetime", release_after_upload);
    run("queued-uploads", queued_uploads);
    run("interleave", interleave);
    run("net", []() { return network(false); });
    run("fallback", []() { return network(true); });
    std::printf("TOTAL %d failed=%d\n", runs, failures);
    return failures || !runs ? 1 : 0;
}
#endif // NCNN_CUDA
