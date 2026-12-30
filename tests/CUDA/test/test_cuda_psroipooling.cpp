// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil_cuda.h"

#if NCNN_CUDA
#include "case_pipeline.h"
#include "gpu.h"

#include <cstdio>

namespace test_cuda_psroipooling {

using namespace cuda_test;

extern const char layer[] = "PSROIPooling";

static int test_psroipooling(int w, int h, int channels, int pw, int ph, float scale, float x0, float y0, float x1, float y1)
{
    ncnn::ParamDict pd;
    pd.set(0, pw);
    pd.set(1, ph);
    pd.set(2, scale);
    pd.set(3, channels);

    ncnn::Mat roi(4);
    roi[0] = x0;
    roi[1] = y0;
    roi[2] = x1;
    roi[3] = y1;
    ncnn::Mat features = RandomMat(w, h, channels * pw * ph);
    return test_layer(layer, pd, {}, {features, roi}, 1, "pooled=%dx%d scale=%g roi=[%g,%g,%g,%g]",
                      pw, ph, scale, x0, y0, x1, y1);
}

struct StreamCase
{
    explicit StreamCase(const ncnn::CudaDevice* device) : cmd(device) {}

    ncnn::CudaCompute cmd;
    cudaStream_t stream = nullptr;
    ncnn::Option opt;
    std::vector<ncnn::CudaMat> input, output;
    std::vector<ncnn::Mat> reference, actual;
};

static int check_streams(Precision precision)
{
    int index;
    if (cudaGetDevice(&index) != cudaSuccess)
        return 1;
    const ncnn::CudaDevice* device = ncnn::get_gpu_device_cuda(index);
    if (!device || !device->is_valid())
        return 1;

    ncnn::ParamDict pd;
    pd.set(0, 3);
    pd.set(1, 2);
    pd.set(2, 1.f);
    pd.set(3, 2);
    Pipeline cpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cpu(layer)), fp32_options()};
    Pipeline gpu{std::unique_ptr<ncnn::Layer>(ncnn::create_layer_cuda(layer)), fp32_options()};
    if (!cpu.op || !gpu.op || !gpu.op->support_cuda)
        return 1;
    gpu.op->cudadev = device;
    gpu.opt.use_cuda = true;
    gpu.opt.cuda_device_index = index;
    gpu.opt.use_fp16_storage = precision == Precision::fp16;
    gpu.opt.use_bf16_storage = precision == Precision::bf16;
    if (cpu.op->load_param(pd) || gpu.op->load_param(pd) || !cpu.prepare({}) || !gpu.prepare({}))
        return 1;

    StreamCase runs[] = {StreamCase(device), StreamCase(device)};
    for (int i = 0; i < 2; ++i)
    {
        StreamCase& r = runs[i];
        if (r.cmd.get_stream(r.stream) || !r.stream || !r.cmd.blob_allocator())
            return 1;
        r.opt = gpu.opt;
        r.opt.blob_cudaallocator = r.opt.workspace_cudaallocator = r.cmd.blob_allocator();
        ncnn::Mat features(7, 5, 12), roi(4);
        features.fill(i == 0 ? -2.f : 3.f);
        roi[0] = roi[1] = (float)i;
        roi[2] = 6.f;
        roi[3] = 4.f;
        std::vector<ncnn::Mat> inputs = {features, roi};
        r.reference.resize(1);
        if (cpu.op->forward(inputs, r.reference, cpu.opt))
            return 1;
        for (auto& m : r.reference)
            m = encode(m, precision);
        r.input.resize(inputs.size());
        for (size_t j = 0; j < inputs.size(); ++j)
        {
            r.cmd.record_clone(encode(inputs[j], precision), r.input[j], r.opt);
            if (r.input[j].empty())
                return 1;
        }
    }
    if (runs[0].stream == runs[1].stream || runs[0].input[0].gpu_data == runs[1].input[0].gpu_data)
        return 1;

    // Enqueue both outputs and downloads before waiting on either command.
    for (StreamCase& r : runs)
    {
        r.output.resize(1);
        if (gpu.op->forward(r.input, r.output, r.cmd, r.opt))
            return 1;
        r.actual.resize(1);
        r.cmd.record_clone(r.output[0], r.actual[0], r.opt);
    }
    const CaseOptions options{precision};
    const std::vector<ncnn::Mat> empty;
    for (StreamCase& r : runs)
    {
        if (r.cmd.submit_and_wait())
            return 1;
        const LayerCase check{layer, precision, pd, empty, empty, r.reference, options};
        for (size_t j = 0; j < r.actual.size(); ++j)
            if (!matches(r.actual[j], r.reference[j], check))
                return 1;
    }
    // An input channel is required for every (output, bin) pair.
    StreamCase& first = runs[0];
    ncnn::Mat bad(7, 5, 11);
    bad.fill(0.f);
    first.cmd.record_clone(encode(bad, precision), first.input[0], first.opt);
    std::vector<ncnn::Mat> result(1);
    if (cpu.op->forward({bad, ncnn::Mat(4)}, result, cpu.opt) != -1
        || gpu.op->forward(first.input, first.output, first.cmd, first.opt) != -1 || first.cmd.submit_and_wait())
        return 1;
    std::printf("%s %s streams=%p,%p\n", layer, precision_name(precision), (void*)runs[0].stream, (void*)runs[1].stream);
    return 0;
}

int run()
{
    return 0
           || test_psroipooling(1, 1, 1, 1, 1, 1.f, 0.f, 0.f, 0.f, 0.f)
           || test_psroipooling(13, 9, 5, 5, 3, 0.5f, -2.5f, 1.5f, 23.f, 17.f)
           || test_psroipooling(17, 15, 7, 3, 7, 0.25f, 3.5f, 6.f, 91.5f, 40.25f)
           || test_psroipooling(11, 7, 3, 4, 5, 1.f, 4.f, 3.f, 1.f, 2.f)
           || test_psroipooling(7, 3, 2, 2, 3, 1.f, 8.f, -5.f, 9.f, -2.f)
           || test_psroipooling(45, 33, 9, 1, 1, 1.f, 0.f, 0.f, 44.f, 32.f)
           || test_psroipooling(16, 17, 8, 7, 7, 0.0625f, 5.5f, 4.25f, 191.f, 207.f)
           // One output bin on either side of each cooperative reduction threshold.
           || test_psroipooling(5, 3, 5, 1, 1, 1.f, 0.f, 0.f, 4.f, 2.f)
           || test_psroipooling(4, 4, 5, 1, 1, 1.f, 0.f, 0.f, 3.f, 3.f)
           || test_psroipooling(8, 7, 5, 1, 1, 1.f, 0.f, 0.f, 7.f, 6.f)
           || test_psroipooling(9, 7, 5, 1, 1, 1.f, 0.f, 0.f, 8.f, 6.f)
           || test_psroipooling(127, 1, 7, 1, 1, 1.f, 0.f, 0.f, 126.f, 0.f)
           || test_psroipooling(16, 8, 7, 1, 1, 1.f, 0.f, 0.f, 15.f, 7.f)
           || test_psroipooling(33, 31, 3, 1, 1, 1.f, 0.f, 0.f, 32.f, 30.f)
           || test_psroipooling(32, 32, 3, 1, 1, 1.f, 0.f, 0.f, 31.f, 31.f)
           || test_psroipooling(32, 32, 3, 1, 1, 1.f, 70.f, 70.f, 71.f, 71.f)
           || test_check("two independent streams", check_streams);
}

} // namespace test_cuda_psroipooling
#endif // NCNN_CUDA
