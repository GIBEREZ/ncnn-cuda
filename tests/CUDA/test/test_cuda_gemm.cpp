// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"
#include "support/gemm_fixture.h"
#include "common/layer_case.h"

#include <cstdio>

#if NCNN_CUDA
namespace test_cuda_gemm {

using namespace cuda_test;

extern const char layer[] = "Gemm";

static int test_cuda_gemm(int m, int n, int k, bool constant_b)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(5, int(constant_b));
    pd.set(6, 1);
    pd.set(8, n);
    pd.set(9, k);
    pd.set(10, -1);

    const auto a = make_input(ncnn::Mat(k, m), 0.25f);
    const auto b = make_input(ncnn::Mat(k, n), 0.125f, 0.f, 31);
    if (constant_b) return test_layer(layer, pd, {b}, a, "constantB=1 n=%d", n);
    return test_layer(layer, pd, {}, {a, b}, 1, "constantB=0");
}

static int test_cuda_gemm_dynamic_b()
{
    return 0
           || test_cuda_gemm(1, 5, 7, false)
           || test_cuda_gemm(13, 17, 31, false)
           || test_cuda_gemm(16, 32, 64, false);
}

static int test_cuda_gemm_constant_b()
{
    return 0
           || test_cuda_gemm(1, 17, 13, true)
           || test_cuda_gemm(7, 5, 13, true)
           || test_cuda_gemm(32, 32, 128, true);
}

static int test_cuda_gemm_w8a8(int m, int n, int k, bool bias)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(8, n);
    pd.set(9, k);
    pd.set(10, bias ? 4 : -1);
    pd.set(18, 2);

    const auto b = make_input(ncnn::Mat(k, n), 63.f);
    std::vector<ncnn::Mat> weights = {encode(b, Precision::int8)};
    if (bias) weights.push_back(make_input(ncnn::Mat(n, 1), 0.125f));
    ncnn::Mat scale(1);
    scale[0] = 64.f;
    weights.push_back(scale);

    const auto a = make_input(ncnn::Mat(k, m), 0.875f, 0.013f, 11);
    return test_layer(layer, pd, weights, a, "W8A8 n=%d bias=%d", n, bias);
}

#if NCNN_INT8 || NCNN_WEIGHT_QUANT
// test_layer short-circuits on the first failed backend. Preserve its failure
// and collect the hinted result too, including every backend's own status.
static void diagnose_hinted_gemm(const ncnn::ParamDict& pd, const std::vector<ncnn::Mat>& weights,
                                 const std::vector<ncnn::Mat>& inputs)
{
    const CaseOptions options{current_precision(), Path::forward, true};
    const BackendResults result = run_layer(layer, pd, weights, inputs, 1, options);
    auto status = [](const Timing& t) {
        return t.status == Status::passed ? "PASS" : t.reason ? t.reason : "unavailable";
    };
    std::fprintf(stderr, "Gemm %s diagnostic hint=1 term=%d N=%d K=%d fp32Out=%d CPU=%s CUDA=%s Vulkan=%s max_abs=%.9g\n",
                 precision_name(options.precision), pd.get(18, 0), pd.get(8, 0), pd.get(9, 0), pd.get(13, 0),
                 status(result.cpu), status(result.cuda), status(result.vulkan), result.cuda.max_abs_error);
}
#endif

#if NCNN_WEIGHT_QUANT
static int test_cuda_gemm_int8_weights(int term, int m, int n, int k, int rotation = 0)
{
    ncnn::ParamDict pd;
    pd.set(3, 1);
    pd.set(5, 1);
    pd.set(6, 1);
    pd.set(8, n);
    pd.set(9, k);
    pd.set(10, 4);
    pd.set(18, term);
    pd.set(23, rotation);

    const int block = term >= 901 ? k : term == 900 ? 32 : 32 << (term % 10);
    const int groups = (k - 1) / block + 1;
    ncnn::Mat b(k, n, (size_t)1u);
    ncnn::Mat scales(term == 900 ? groups * 2 : groups, n, term == 900 ? (size_t)1u : (size_t)4u);
    unsigned state = 7767517u;
    for (int j = 0; j < n; j++)
    {
        signed char* codes = b.row<signed char>(j);
        for (int i = 0; i < k; i++)
        {
            state = state * 1664525u + 1013904223u;
            codes[i] = (signed char)((int)(state >> 24) - 128);
        }
        for (int g = 0; g < groups; g++)
        {
            const float step = (1 + (j + 3 * g) % 5) / 512.f;
            if (term == 900)
            {
                // Q8_0 stores little-endian FP16 bytes, unlike the FP32 divisors in block INT8.
                const unsigned short bits = ncnn::float32_to_float16((g & 1) ? -step : step);
                unsigned char* bytes = scales.row<unsigned char>(j);
                bytes[g * 2] = (unsigned char)bits;
                bytes[g * 2 + 1] = (unsigned char)(bits >> 8);
            }
            else
                scales.row(j)[g] = term < 900 ? 1.f / step : step;
        }
    }

    std::vector<ncnn::Mat> weights = {b, make_input(ncnn::Mat(n, 1), 0.125f), scales};
    if (term >= 810 && term <= 812)
        weights.push_back(make_input(ncnn::Mat(k), 0.25f, 1.f, 9));
    const auto a = make_input(ncnn::Mat(k, m), 0.875f, 0.013f, 11);
    const int ret = test_layer(layer, pd, weights, a, "term=%d M=%d N=%d K=%d block=%d rotation=%d", term, m, n, k, block, rotation);
    if (ret) diagnose_hinted_gemm(pd, weights, {a});
    return ret;
}
#endif // NCNN_WEIGHT_QUANT

#if NCNN_INT8
// Count every kernel inside a graph captured on the command stream.
// The two executions below submit distinct data before either readback waits.
static int check_gemm_int8_streams(Precision precision)
{
    struct Run
    {
        GemmFixture fixture;
        cudaStream_t stream = nullptr;
        std::vector<ncnn::Mat> inputs, expected;
        std::vector<ncnn::CudaMat> gpu, output;
        ncnn::Mat result;
    } runs[2];
    const auto opt = [] {
        auto options = fp32_options();
        options.use_int8_storage = options.use_int8_arithmetic = options.use_int8_inference = true;
        return options;
    }();
    ncnn::ParamDict pd;
    pd.set(6, 1);
    pd.set(10, -1);
    pd.set(18, 2);
    std::unique_ptr<ncnn::Layer> cpu(ncnn::create_layer_naive(layer));
    if (!cpu || cpu->load_param(pd))
        return 1;
    for (int i = 0; i < 2; i++)
    {
        Run& r = runs[i];
        GemmFixture& f = r.fixture;
        if (f.init(opt) || f.op->load_param(pd) || !f.op->support_int8_storage || f.prepare()
            || f.cmd->get_stream(r.stream))
            return 1;
        r.inputs = {make_input(ncnn::Mat(67, 5), 0.25f, 0.01f, 7 + i),
                    make_input(ncnn::Mat(37, 67), 0.125f, 0.02f, 31 + 3 * i)};
        r.expected.resize(1);
        if (cpu->forward(r.inputs, r.expected, opt))
            return 1;

        r.gpu.resize(2);
        r.output.resize(1);
        for (int j = 0; j < 2; j++)
            f.cmd->record_clone(r.inputs[j], r.gpu[j], f.opt);
        const ncnn::CudaMat* bindings[] = {&r.gpu[0], &r.gpu[1]};
        if (f.cmd->record_graph(bindings, 2, 65536, [&](cudaStream_t stream) {
                std::vector<ncnn::CudaMat> captured(1);
                if (stream != r.stream || f.op->forward(r.gpu, captured, *f.cmd, f.opt))
                    return 1;
                cudaStreamCaptureStatus status;
                cudaGraph_t graph = nullptr;
#if CUDART_VERSION >= 13000
                if (cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph) != cudaSuccess)
                    return 1;
#else
                if (cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, nullptr, nullptr) != cudaSuccess)
                    return 1;
#endif
                size_t count = 0;
                if (status != cudaStreamCaptureStatusActive || !graph || cudaGraphGetNodes(graph, nullptr, &count) != cudaSuccess)
                    return 1;
                std::vector<cudaGraphNode_t> nodes(count);
                if (cudaGraphGetNodes(graph, nodes.data(), &count) != cudaSuccess)
                    return 1;
                int kernels = 0;
                for (cudaGraphNode_t node : nodes)
                {
                    cudaGraphNodeType type;
                    if (cudaGraphNodeGetType(node, &type) != cudaSuccess)
                        return 1;
                    if (type == cudaGraphNodeTypeKernel)
                        kernels++;
                }
                // B absmax, scale, transpose/quantize B, quantize A, integer dots.
                std::printf("Gemm dynamic INT8 stream=%p captured kernels=%d\n", (void*)stream, kernels);
                return kernels == 5 ? 0 : 1;
            }))
            return 1;
    }
    if (runs[0].stream == runs[1].stream || runs[0].gpu[0].gpu_data == runs[1].gpu[0].gpu_data)
        return 1;
    for (Run& r : runs)
    {
        GemmFixture& f = r.fixture;
        if (f.op->forward(r.gpu, r.output, *f.cmd, f.opt))
            return 1;
        f.cmd->record_clone(r.output[0], r.result, f.opt);
    }
    const std::vector<ncnn::Mat> weights;
    const CaseOptions options{precision};
    for (Run& r : runs)
    {
        const LayerCase c{layer, precision, pd, weights, r.inputs, r.expected, options};
        if (r.fixture.cmd->submit_and_wait() || !matches(r.result, r.expected[0], c) || r.fixture.finish())
            return 1;
    }
    return 0;
}

// Term 2 serializes only constant operands and their scales. A has
// one scale per logical row, B has one scale for the whole matrix.
static int test_cuda_gemm_int8_layout(int m, int n, int k, int constants, int layout, int bias, bool zeros = false, bool force_fp32 = false)
{
    const bool constant_a = (constants & 1) != 0;
    const bool constant_b = (constants & 2) != 0;
    const bool transpose_a = (layout & 1) != 0;
    const bool transpose_b = (layout & 2) != 0;
    const bool padded = (layout & 4) != 0;
    const bool constant_c = bias < 0 || (layout & 8) != 0;
    ncnn::ParamDict pd;
    pd.set(0, 0.75f);
    pd.set(1, 0.5f);
    pd.set(2, (int)transpose_a);
    pd.set(3, (int)transpose_b);
    pd.set(4, (int)constant_a);
    pd.set(5, (int)constant_b);
    pd.set(6, (int)constant_c);
    pd.set(7, m);
    pd.set(8, n);
    pd.set(9, k);
    pd.set(10, bias);
    pd.set(11, (int)padded);
    pd.set(13, (int)force_fp32);
    pd.set(14, (layout >> 4) & 1);
    pd.set(18, 2);

    std::vector<ncnn::Mat> weights, inputs;
    auto matrix = [&](int w, int h, bool constant, int phase) {
        if (constant)
        {
            weights.push_back(encode(make_input(ncnn::Mat(w, h), 91.f, 0.f, phase), Precision::int8));
            return;
        }
        ncnn::Mat a = make_input(padded ? ncnn::Mat(w, 1, h) : ncnn::Mat(w, h), 0.875f, 0.013f, phase);
        if (zeros)
            a.fill(0.f);
        inputs.push_back(a);
    };
    matrix(transpose_a ? m : k, transpose_a ? k : m, constant_a, 11);
    matrix(transpose_b ? k : n, transpose_b ? n : k, constant_b, 31);
    if (bias >= 0)
    {
        const ncnn::Mat c = bias == 0 ? ncnn::Mat(1) : bias == 1 ? ncnn::Mat(m) : bias == 2 ? ncnn::Mat(1, m)
                          : bias == 3 ? ncnn::Mat(n, m) : ncnn::Mat(n, 1);
        (constant_c ? weights : inputs).push_back(make_input(c, 0.125f, 0.f, 17));
    }
    if (constant_a)
    {
        ncnn::Mat scales(m);
        for (int i = 0; i < m; i++)
            scales[i] = 64.f + i % 11;
        weights.push_back(scales);
    }
    if (constant_b)
    {
        ncnn::Mat scale(1);
        scale[0] = 96.f;
        weights.push_back(scale);
    }

    const int ret = test_layer(layer, pd, weights, inputs, 1,
                               "term=2 M=%d N=%d K=%d constantA=%d constantB=%d transA=%d transB=%d N1M=%d transOut=%d C=%d constantC=%d zeros=%d fp32Out=%d",
                               m, n, k, (int)constant_a, (int)constant_b, (int)transpose_a, (int)transpose_b,
                               (int)padded, (layout >> 4) & 1, bias, (int)constant_c, (int)zeros, (int)force_fp32);
    if (ret) diagnose_hinted_gemm(pd, weights, inputs);
    return ret;
}

static int test_cuda_gemm_int8_layouts()
{
    int ret = 0;
    for (int constants = 0; constants < 4; ++constants)
    {
        for (int layout = 0; layout < 4; ++layout)
        {
            ret |= test_cuda_gemm_int8_layout(5, 37, 67, constants, layout, -1);
            ret |= test_cuda_gemm_int8_layout(7, 19, 35, constants, layout | 4 | 16, layout);
            ret |= test_cuda_gemm_int8_layout(8, 32, 64, constants, layout | 8, 4);
        }
    }
    ret |= test_cuda_gemm_int8_layout(1, 1, 1, 0, 0, -1, true);
    ret |= test_cuda_gemm_int8_layout(3, 33, 257, 1, 2, -1, true);
    ret |= test_cuda_gemm_int8_layout(32, 256, 128, 0, 0, 4);
    ret |= test_cuda_gemm_int8_layout(33, 256, 128, 1, 1, 3);
    ret |= test_cuda_gemm_int8_layout(32, 256, 128, 3, 3, 4);
    return ret;
}
#endif // NCNN_INT8

int run()
{
    const Precision precision = current_precision();
    if (precision == Precision::int8)
    {
        int ret = test_cuda_gemm_w8a8(1, 13, 31, false)
                  || test_cuda_gemm_w8a8(5, 37, 67, true)
                  || test_cuda_gemm_w8a8(16, 32, 128, false);
#if NCNN_INT8
        ret |= test_check("Gemm dynamic INT8 command streams", check_gemm_int8_streams);
        ret |= test_cuda_gemm_int8_layouts();
#endif
#if NCNN_WEIGHT_QUANT
        for (int term : {800, 801, 802, 810, 811, 812, 900, 901, 902})
        {
            ret |= test_cuda_gemm_int8_weights(term, 5, 37, term < 900 ? 131 : 96, term >= 901 ? 16 : 0);
            ret |= test_cuda_gemm_int8_weights(term, 17, 512, 256);
        }
#endif // NCNN_WEIGHT_QUANT
        return ret;
    }

    int ret = test_cuda_gemm_dynamic_b()
              || test_cuda_gemm_constant_b()
              || check_special_paths();
#if NCNN_INT8
    if (precision == Precision::fp16 || precision == Precision::bf16)
    {
        ret |= test_cuda_gemm_int8_layout(5, 37, 67, 0, 4, -1);
        ret |= test_cuda_gemm_int8_layout(7, 19, 35, 1, 3, 4);
        ret |= test_cuda_gemm_int8_layout(16, 32, 128, 2, 2, 4);
        ret |= test_cuda_gemm_int8_layout(8, 32, 64, 3, 3, 4);
        ret |= test_cuda_gemm_int8_layout(5, 37, 67, 3, 0, -1);
        ret |= test_cuda_gemm_int8_layout(5, 37, 67, 0, 3, 4, false, true);
    }
#endif
#if NCNN_WEIGHT_QUANT
    if (precision == Precision::fp16 || precision == Precision::bf16)
    {
        for (int term : {800, 801, 802, 810, 811, 812, 900, 901, 902})
            ret |= test_cuda_gemm_int8_weights(term, 5, 37, term < 900 ? 131 : 96, term >= 901 ? 16 : 0);
    }
#endif
    return ret;
}

} // namespace test_cuda_gemm
#endif // NCNN_CUDA
