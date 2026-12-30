// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "case_pipeline.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#include <cstdio>

namespace cuda_test {
using namespace ncnn;

namespace {

struct Events
{
    cudaEvent_t start = nullptr, end = nullptr;
    ~Events()
    {
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
    }
};

static int expected_input_bits(const LayerCase& c, size_t input)
{
    // Dequantization consumes INT32 accumulators. W8A8 and quantized
    // convolutions receive FP32 activations and quantize inside the layer.
    if (named(c.layer, {"Dequantize", "Requantize", "Embed"})) return 32;
    if (std::string_view(c.layer) == "GridSample" && c.precision == Precision::int8 && input == 1) return 32;
    if (c.precision == Precision::fp16 || c.precision == Precision::bf16) return 16;
    if (c.precision != Precision::int8 || native_quantization(c.layer) || quantized_model(c.layer, c.params)) return 32;
    return 8;
}

static Timing prepare_cuda(const LayerCase& c, Pipeline& p, const CudaDevice* device, int index, CudaCompute& cmd)
{
    if (!p.op) return skip("no CUDA layer");
    p.op->cudadev = device;
    p.opt.use_cuda = true;
    p.opt.cuda_device_index = index;
    p.opt.blob_cudaallocator = p.opt.workspace_cudaallocator = cmd.blob_allocator();
    p.opt.use_fp16_storage = c.precision == Precision::fp16;
    p.opt.use_bf16_storage = c.precision == Precision::bf16;
    if (std::string_view(c.layer) == "MatMul" && (p.opt.use_fp16_storage || p.opt.use_bf16_storage))
    {
        p.opt.use_fp16_arithmetic = p.opt.use_fp16_storage;
        p.opt.use_cooperative_matrix = true;
    }
    const bool w8a8 = gemm_w8a8(c.layer, c.params);
    p.opt.use_int8_storage = c.precision == Precision::int8 || (std::string_view(c.layer) == "Gemm" && quantized_model(c.layer, c.params));
    p.opt.use_int8_inference = p.opt.use_int8_storage;
    if (named(c.layer, {"RNN", "GRU", "LSTM", "SDPA", "MultiHeadAttention"}) && quantized_model(c.layer, c.params))
        p.opt.use_int8_arithmetic = true;
    if (w8a8)
    {
        p.opt.use_int8_arithmetic = true;
        p.opt.use_cooperative_matrix = true;
    }
    if (p.op->load_param(c.params) != 0) return fail("CUDA load_param");
    if (!p.op->support_cuda) return skip("unsupported CUDA parameters");
    if ((p.opt.use_fp16_storage && !device->info.support_fp16_storage()) ||
        (p.opt.use_bf16_storage && !device->info.support_bf16_storage()))
        return skip("unsupported CUDA device storage");
    if ((p.opt.use_fp16_storage && !p.op->support_fp16_storage) ||
        (p.opt.use_bf16_storage && !p.op->support_bf16_storage) ||
        ((quantized_model(c.layer, c.params) || (p.opt.use_int8_storage &&
          named(c.layer, {"ReLU", "ArgMax", "Pooling", "Pooling1D", "Pooling3D", "GridSample", "Interp", "Dropout"}))) &&
         !p.op->support_int8_storage))
        return skip("unsupported CUDA layer storage");
    apply_shape_hint(c, *p.op);
    if (!p.prepare(c.weights)) return fail("CUDA model or pipeline");
    if (!p.op->support_cuda) return skip("unsupported CUDA pipeline");
    {
        CudaTransfer transfer(device);
        // Weights outlive an individual computation and cannot use its stream pool.
        Option upload = p.opt;
        upload.blob_allocator = upload.workspace_allocator = nullptr;
        upload.blob_cudaallocator = upload.workspace_cudaallocator = nullptr;
        if (p.op->upload_model(transfer, upload) != 0 || transfer.submit_and_wait() != 0)
            return fail("CUDA model upload");
    }
    return {Status::passed, 0, nullptr};
}

static Timing upload_inputs(const LayerCase& c, const Pipeline& p, CudaCompute& cmd, std::vector<CudaMat>& uploaded,
                            CudaExecution& execution)
{
    const auto& inputs = c.inputs;
    const size_t populated = populated_inputs(c.layer, c.params, inputs);
    for (size_t i = 0; i < populated; ++i)
    {
        // Inputs have already been encoded. A second cast would change the oracle.
        if (inputs[i].elembits() != expected_input_bits(c, i))
            return fail("CUDA input precision does not match the declared path");
        Mat raw = inputs[i];
        if (raw.elempack != 1)
        {
            if (std::string_view(c.layer) != "Packing") return skip("CUDA requires pack1 input");
            // Packing encodes lanes in CudaMat::elemsize. Preserve the packed
            // byte width and cstep while copying each packed element verbatim.
            raw.elempack = 1;
        }
        cmd.record_clone(raw, uploaded[i], p.opt);
        if (uploaded[i].empty() || uploaded[i].elemsize != inputs[i].elemsize) return fail("CUDA input upload");
        if (uploaded[i].dims != raw.dims || uploaded[i].w != raw.w || uploaded[i].h != raw.h ||
            uploaded[i].d != raw.d || uploaded[i].c != raw.c)
            return fail("CUDA input shape");
    }
    if (cmd.submit_and_wait() != 0) return fail("CUDA upload submission");
    for (size_t i = 0; i < populated; ++i)
        execution.input_bits.push_back(int(uploaded[i].elemsize * 8 / inputs[i].elempack));
    for (const Mat& weight : c.weights) execution.model_bits.push_back(weight.elembits());
    return {Status::passed, 0, nullptr};
}

static Timing check_outputs(const LayerCase& c, const Pipeline& p, CudaCompute& cmd, const std::vector<CudaMat>& uploaded,
                            const std::vector<CudaMat>& out, CudaExecution& execution, float& max_abs_error)
{
    const auto& inputs = c.inputs;
    const auto& reference = c.reference;
    if (out.size() != reference.size()) return fail("CUDA output count");
    std::vector<Mat> host(out.size());
    for (size_t j = 0; j < out.size(); ++j)
    {
        const auto& gpu = out[j];
        if (reference[j].empty())
        {
            if (!gpu.empty() || gpu.gpu_data) return fail("CUDA expected an empty output");
            if (execution.output_bits.size() == j) execution.output_bits.push_back(0);
            continue;
        }
        if (gpu.empty() || gpu.elemsize != reference[j].elemsize) return fail("CUDA output storage");
        if (!execution.inplace && named(c.layer, {"DeepCopy", "ReLU"}) && gpu.gpu_data == uploaded[0].gpu_data)
            return fail("CUDA forward aliased its input");
        if (std::string_view(c.layer) == "Split" && gpu.gpu_data != uploaded[0].gpu_data)
            return fail("CUDA Split did not share its input");
        if (execution.output_bits.size() == j)
            execution.output_bits.push_back(int(gpu.elemsize * 8 / reference[j].elempack));
        cmd.record_clone(gpu, host[j], p.opt);
    }
    Mat original;
    const bool check_input = !c.options.benchmark && !execution.inplace && std::string_view(c.layer) == "ReLU";
    if (check_input) cmd.record_clone(uploaded[0], original, p.opt);
    if (cmd.submit_and_wait() != 0) return fail("CUDA readback");
    if (check_input && !matches(original, inputs[0], c, nullptr, true))
        return fail("CUDA forward modified its input");
    for (size_t j = 0; j < host.size(); ++j)
    {
        if (std::string_view(c.layer) == "Packing")
        {
            const size_t lane = c.precision == Precision::fp32 ? 4u : c.precision == Precision::int8 ? 1u : 2u;
            if (host[j].elemsize != lane * reference[j].elempack) return fail("CUDA packing width");
            host[j].elempack = int(host[j].elemsize / lane);
        }
        if (!matches(host[j], reference[j], c, &max_abs_error)) return fail("CUDA output differs from CPU");
    }
    return {Status::passed, 0, nullptr};
}

} // namespace

Timing measure_cuda(const LayerCase& c, PrecisionInfo& info, CudaExecution& execution)
{
    const std::vector<Mat>& inputs = c.inputs;
    const std::vector<Mat>& reference = c.reference;
    int index;
    if (cudaGetDevice(&index) != cudaSuccess) return fail("CUDA device query");
    const CudaDevice* device = get_gpu_device_cuda(index);
    if (!device || !device->is_valid()) return fail("CUDA device unavailable");

    CudaCompute cmd(device);
    cudaStream_t stream = nullptr;
    if (cmd.get_stream(stream) != 0 || !stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        !cmd.blob_allocator()) return fail("CUDA command stream or allocator");

    Pipeline p{std::unique_ptr<Layer>(create_layer_cuda(c.layer)), fp32_options()};
    const Timing prepared = prepare_cuda(c, p, device, index, cmd);
    if (prepared.status != Status::passed) return prepared;
    std::vector<CudaMat> uploaded(inputs.size());
    const Timing transferred = upload_inputs(c, p, cmd, uploaded, execution);
    if (transferred.status != Status::passed) return transferred;

    const bool inplace = use_inplace(c, *p.op);
    execution.supports_inplace = p.op->support_inplace;
    execution.inplace = inplace;
    if (p.op->one_blob_only && (inputs.size() != 1 || reference.size() != 1)) return fail("CUDA input/output count");
    if (c.options.path == Path::inplace && !inplace) return skip("no CUDA inplace path");
    const int samples = c.options.benchmark ? repeats : 0;
    float max_abs_error = 0.f;
    Events events;
    if (samples && (cudaEventCreate(&events.start) != cudaSuccess || cudaEventCreate(&events.end) != cudaSuccess))
        return fail("CUDA event creation");
    double total = 0;
    for (int i = 0; i <= samples; ++i)
    {
        std::vector<CudaMat> out(reference.size());
        if (inplace)
        {
            for (size_t j = 0; j < inputs.size(); ++j)
            {
                cmd.record_clone(uploaded[j], out[j], p.opt);
                if (out[j].empty()) return fail("CUDA inplace input reset");
            }
        }
        // Reset is ordered before the start event on the command's own stream.
        if (i && cudaEventRecord(events.start, stream) != cudaSuccess) return fail("CUDA start event");
        int ret;
        if (inplace)
            ret = p.op->one_blob_only ? p.op->forward_inplace(out[0], cmd, p.opt) : p.op->forward_inplace(out, cmd, p.opt);
        else
            ret = p.op->one_blob_only ? p.op->forward(uploaded[0], out[0], cmd, p.opt) : p.op->forward(uploaded, out, cmd, p.opt);
        if (ret != 0)
        {
            std::fprintf(stderr, "%s CUDA %s returned %d\n", c.layer, inplace ? "inplace" : "forward", ret);
            return fail("CUDA forward");
        }
        const cudaError_t launch = cudaGetLastError();
        if (launch != cudaSuccess)
        {
            std::fprintf(stderr, "%s kernel launch: %s\n", c.layer, cudaGetErrorString(launch));
            return fail("CUDA kernel launch");
        }
        if (i)
        {
            float ms;
            if (cudaEventRecord(events.end, stream) != cudaSuccess || cudaEventSynchronize(events.end) != cudaSuccess ||
                cudaEventElapsedTime(&ms, events.start, events.end) != cudaSuccess)
                return fail("CUDA event timing");
            total += ms;
        }
        if (i != 0 && i != samples) continue;
        cudaStream_t submitted = nullptr;
        if (cmd.get_stream(submitted) != 0 || submitted != stream) return fail("CUDA command stream changed");
        const Timing checked = check_outputs(c, p, cmd, uploaded, out, execution, max_abs_error);
        if (checked.status != Status::passed) return checked;
    }
    char handle[48];
    std::snprintf(handle, sizeof(handle), "%p", static_cast<void*>(stream));
    execution.stream = handle;
    info = cuda_precision(c, p.opt, inplace);
    return {Status::passed, samples ? total / samples : 0, nullptr, max_abs_error};
}

} // namespace cuda_test
#endif // NCNN_CUDA
