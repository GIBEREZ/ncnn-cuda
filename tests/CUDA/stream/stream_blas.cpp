// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"
#include "gpu.h"

#if NCNN_CUDA
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cstdio>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "%s:%d check failed: %s\n", __func__, __LINE__, #expr); return false; } } while (0)

namespace {

using namespace ncnn;
static const CudaDevice* dev;

static bool handle_errors()
{
    // A capture cannot create either kind of handle. Run before the first warmup.
    CudaCompute cmd(dev);
    CudaMat x(32, (size_t)4u, cmd.blob_allocator());
    CHECK(!x.empty());
    const CudaMat* bindings[] = {&x};
    cublasHandle_t handle = nullptr;
    cublasLtHandle_t lt = nullptr;
    bool attempted = false;
    CHECK(cmd.record_graph(bindings, 1, [&](cudaStream_t) -> int {
        attempted = true;
        if (cmd.get_cublas_handle(handle) == 0 || handle) return -2;
        if (cmd.get_cublaslt_handle(lt) == 0 || lt) return -2;
        return -3;
    }) == -3);
    CHECK(attempted && !cmd.reset());

    // An unsupported mode must clear the output without corrupting a cached handle.
    CHECK(!cmd.get_cublas_handle(handle) && handle);
    cublasHandle_t cached = handle;
    CHECK(cmd.get_cublas_handle(handle, -1) != 0 && !handle);
    CHECK(!cmd.get_cublas_handle(handle) && handle == cached);
    CHECK(!cmd.get_cublaslt_handle(lt) && lt);

    // Invalid borrowed commands cannot leak the previous result or use the default stream.
    CudaBlobAllocator invalid(dev, nullptr);
    CudaCompute rejected(invalid);
    CHECK(rejected.get_cublas_handle(handle) != 0 && !handle);
    CHECK(rejected.get_cublaslt_handle(lt) != 0 && !lt);
    return true;
}

static bool bindings()
{
    CudaCompute a(dev), b(dev);
    cudaStream_t sa = nullptr, sb = nullptr;
    CHECK(!a.get_stream(sa) && !b.get_stream(sb) && sa != sb);
    const cublasMath_t modes[] = {CUBLAS_DEFAULT_MATH, CUBLAS_PEDANTIC_MATH, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION};
    cublasHandle_t handles[6] = {};
    for (int j = 0; j < 6; ++j)
    {
        CudaCompute& cmd = j < 3 ? a : b;
        CHECK(!cmd.get_cublas_handle(handles[j], modes[j % 3]) && handles[j]);
        for (int i = 0; i < j; ++i) CHECK(handles[i] != handles[j]);
        cublasHandle_t again = nullptr;
        CHECK(!cmd.get_cublas_handle(again, modes[j % 3]) && again == handles[j]);
        cudaStream_t actual = nullptr;
        cublasMath_t mode;
        cublasPointerMode_t pointers;
        CHECK(cublasGetStream(again, &actual) == CUBLAS_STATUS_SUCCESS && actual == (j < 3 ? sa : sb));
        CHECK(cublasGetMathMode(again, &mode) == CUBLAS_STATUS_SUCCESS && mode == modes[j % 3]);
        CHECK(cublasGetPointerMode(again, &pointers) == CUBLAS_STATUS_SUCCESS && pointers == CUBLAS_POINTER_MODE_HOST);
    }

    cublasLtHandle_t la = nullptr, lb = nullptr, reuse = nullptr;
    CHECK(!a.get_cublaslt_handle(la));
    CHECK(!b.get_cublaslt_handle(lb));
    CHECK(la && lb && la == lb);
    CHECK(!a.reset() && !a.get_cublaslt_handle(reuse) && reuse == la);
    cublasHandle_t same = nullptr;
    CHECK(!a.get_cublas_handle(same) && same == handles[0]);
    return true;
}

static bool lt_on_two_streams()
{
    CudaCompute a(dev), b(dev);
    CudaCompute* cmd[] = {&a, &b};
    CudaMat left[2], identity[2], result[2];
    Mat input[2], actual[2];
    cudaStream_t streams[2] = {};
    cublasLtHandle_t context[2] = {};
    Option opt;
    opt.use_fp16_storage = false;
    opt.use_bf16_storage = false;
    const int n = 32;
    Mat unit(n, n);
    unit.fill(0.f);
    for (int i = 0; i < n; ++i) unit.row(i)[i] = 1.f;
    for (int lane = 0; lane < 2; ++lane)
    {
        input[lane].create(n, n);
        for (int i = 0; i < n * n; ++i)
            input[lane][i] = (float)(i % 31 - 15 + lane * 37);
        CHECK(!cmd[lane]->get_stream(streams[lane]) && streams[lane]);
        CHECK(!cmd[lane]->get_cublaslt_handle(context[lane]) && context[lane]);
        cmd[lane]->record_clone(input[lane], left[lane], opt);
        cmd[lane]->record_clone(unit, identity[lane], opt);
        result[lane].create_like(left[lane], cmd[lane]->blob_allocator());
        CHECK(!left[lane].empty() && !identity[lane].empty() && !result[lane].empty());
    }
    CHECK(context[0] == context[1] && streams[0] != streams[1]);
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t layout = nullptr;
    CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasLtMatrixLayoutCreate(&layout, CUDA_R_32F, n, n, n) == CUBLAS_STATUS_SUCCESS);
    const float one = 1.f, zero = 0.f;
    for (int i = 0; i < 2; ++i)
    {
        CHECK(cublasLtMatmul(context[i], op, &one, left[i].gpu_data, layout, identity[i].gpu_data, layout,
                             &zero, result[i].gpu_data, layout, result[i].gpu_data, layout,
                             nullptr, nullptr, 0, streams[i]) == CUBLAS_STATUS_SUCCESS);
        cmd[i]->record_clone(result[i], actual[i], opt);
    }
    CHECK(!b.submit_and_wait() && !a.submit_and_wait());
    CHECK(cublasLtMatrixLayoutDestroy(layout) == CUBLAS_STATUS_SUCCESS);
    CHECK(cublasLtMatmulDescDestroy(op) == CUBLAS_STATUS_SUCCESS);
    for (int j = 0; j < 2; ++j)
    {
        CHECK(!actual[j].empty());
        for (int i = 0; i < n * n; ++i) CHECK(input[j][i] == actual[j][i]);
    }
    return true;
}

static bool graph()
{
    CudaCompute cmd(dev);
    Option opt;
    opt.use_fp16_storage = false;
    opt.use_bf16_storage = false;
    cudaStream_t stream = nullptr;
    CHECK(!cmd.get_stream(stream) && stream);
    Mat host(1025), initial(1025);
    for (int i = 0; i < host.w; ++i)
    {
        host[i] = (float)(i % 37 - 18) * .25f;
        initial[i] = (float)(i % 11);
    }
    CudaMat x, y;
    cmd.record_clone(host, x, opt);
    cmd.record_clone(initial, y, opt);
    CHECK(!x.empty() && !y.empty());
    auto enqueue = [&](cudaStream_t s) {
        if (s != stream) return -1;
        cublasHandle_t handle = nullptr;
        if (cmd.get_cublas_handle(handle) != 0) return -1;
        const float alpha = .5f;
        const cublasStatus_t status = cublasSaxpy(handle, host.w, &alpha, (const float*)x.gpu_data, 1, (float*)y.gpu_data, 1);
        return status == CUBLAS_STATUS_SUCCESS ? 0 : -1;
    };
    CHECK(!enqueue(stream) && !cmd.submit_and_wait());
    const CudaMat* bound[] = {&x, &y};
    CHECK(!cmd.record_graph(bound, 2, enqueue));
    for (int i = 0; i < 3; ++i) CHECK(!cmd.replay_graph());
    Mat actual;
    cmd.record_clone(y, actual, opt);
    CHECK(!cmd.submit_and_wait() && !actual.empty());
    for (int i = 0; i < host.w; ++i) CHECK(actual[i] == initial[i] + host[i] * 2.f);
    CHECK(!cmd.reset());

    cublasHandle_t original = nullptr, pedantic = nullptr;
    CHECK(!cmd.get_cublas_handle(original) && !cmd.get_cublas_handle(pedantic, CUBLAS_PEDANTIC_MATH));
    const size_t capacity = (dev->info.hw_compute_capability_major() >= 9 ? 32 : 4) << 20;
    auto record = [&](cudaStream_t s) -> int {
        cublasHandle_t other = nullptr;
        const int ret = cmd.get_cublas_handle(other, CUBLAS_PEDANTIC_MATH);
        if (ret != 0) return ret;
        if (other != pedantic || enqueue(s)) return -1;
        return enqueue(s);
    };
    CHECK(cmd.record_graph(bound, 2, 256, record) == -100);
    CHECK(cmd.reset() == -100);
    bool caught = false;
    try
    {
        cmd.record_graph(bound, 2, capacity, [&](cudaStream_t s) -> int {
            if (record(s)) return -1;
            throw std::runtime_error("abort cuBLAS capture");
        });
    }
    catch (const std::runtime_error&)
    {
        caught = true;
    }
    CHECK(caught && cmd.reset() != 0);
    for (int repeat = 0; repeat < 2; ++repeat)
    {
        CHECK(!cmd.record_graph(bound, 2, capacity, record));
        CHECK(cmd.graph_workspace_used() == capacity);
        CHECK(!cmd.replay_graph() && !cmd.reset());
        cublasHandle_t again = nullptr;
        cudaStream_t actual_stream = nullptr;
        CHECK(!cmd.get_cublas_handle(again) && again == original);
        CHECK(cublasGetStream(again, &actual_stream) == CUBLAS_STATUS_SUCCESS && actual_stream == stream);
        CHECK(!enqueue(stream));
    }
    cmd.record_clone(y, actual, opt);
    CHECK(!cmd.submit_and_wait() && !actual.empty());
    for (int i = 0; i < host.w; ++i) CHECK(actual[i] == initial[i] + host[i] * 5.f);
    return true;
}

static bool external()
{
    cudaStream_t s = nullptr;
    CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess);
    {
        CudaBlobAllocator allocator(dev, s);
        cublasHandle_t previous = nullptr;
        for (int i = 0; i < 3; ++i)
        {
            CudaCompute cmd(allocator);
            cudaStream_t stream = nullptr;
            cublasHandle_t handle = nullptr;
            CHECK(!cmd.get_stream(stream) && stream == s);
            CHECK(!cmd.get_cublas_handle(handle) && handle);
            CHECK(!i || previous == handle);
            previous = handle;
            cudaStream_t actual = nullptr;
            CHECK(cublasGetStream(handle, &actual) == CUBLAS_STATUS_SUCCESS && actual == s);
        }
    }
    CHECK(cudaStreamQuery(s) == cudaSuccess && cudaStreamDestroy(s) == cudaSuccess);
    return true;
}

} // namespace

int main()
{
    dev = get_gpu_device_cuda();
    if (!dev || !dev->is_valid()) return 2;
    if (!handle_errors()) return 1;
    std::puts("cuBLAS cold capture, mode and stream error handling PASS");
    if (!bindings()) return 1;
    std::puts("cuBLAS stream and math mode isolation PASS");
    if (!lt_on_two_streams()) return 1;
    std::puts("cuBLASLt two streams PASS");
    if (!graph()) return 1;
    std::puts("cuBLAS graph replay PASS");
    if (!external()) return 1;
    std::puts("cuBLAS external stream borrowing PASS");
    return 0;
}
#endif // NCNN_CUDA
