// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "case_pipeline.h"

#if NCNN_CUDA
#include "command.h"
#include "gpu.h"
#if NCNN_VULKAN
#include <chrono>
#include <cstring>

namespace cuda_test {
using namespace ncnn;

static const VulkanDevice* find_device(const char* cuda_uuid, bool& same_device)
{
    if (create_gpu_instance() != 0 || get_gpu_count() == 0) return nullptr;
    if (cuda_uuid && vkGetPhysicalDeviceProperties2KHR)
    {
        for (int i = 0; i < get_gpu_count(); ++i)
        {
            VkPhysicalDeviceIDProperties ids{};
            ids.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
            VkPhysicalDeviceProperties2KHR properties{};
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2_KHR;
            properties.pNext = &ids;
            vkGetPhysicalDeviceProperties2KHR(get_gpu_info(i).physicalDevice(), &properties);
            if (std::memcmp(ids.deviceUUID, cuda_uuid, sizeof(ids.deviceUUID)) == 0)
            {
                same_device = true;
                return get_gpu_device(i);
            }
        }
    }
    return get_gpu_device();
}

Timing measure_vk(const LayerCase& c, const char* cuda_uuid, bool& same_device)
{
    const VulkanDevice* device = find_device(cuda_uuid, same_device);
    if (!device || !device->is_valid()) return skip("no usable Vulkan device");
    VkBlobAllocator blobs(device);
    VkStagingAllocator staging(device);
    VkWeightAllocator weight_gpu(device);
    VkWeightStagingAllocator weight_staging(device);
    Pipeline p{std::unique_ptr<Layer>(create_layer_vulkan(c.layer)), fp32_options()};
    if (!p.op) return skip("no Vulkan layer");
    p.op->vkdev = device;
    p.opt.use_vulkan_compute = true;
    p.opt.blob_vkallocator = p.opt.workspace_vkallocator = &blobs;
    p.opt.staging_vkallocator = &staging;
    const ParamDict& pd = c.params;
    const bool cast = std::string_view(c.layer) == "Cast";
    if (cast && !(pd.get(0, 0) == 1 && pd.get(1, 0) == 2) && !(pd.get(0, 0) == 2 && pd.get(1, 0) == 1))
        return skip("no Vulkan Cast shader for these types");
    if (std::string_view(c.layer) == "Packing" && pd.get(0, 1) != 1 && pd.get(0, 1) != 4)
        return skip("no Vulkan shader for requested packing");
    p.opt.use_fp16_storage = c.precision == Precision::fp16 || cast;
    p.opt.use_bf16_storage = c.precision == Precision::bf16;
    if (std::string_view(c.layer) == "MatMul" && (p.opt.use_fp16_storage || p.opt.use_bf16_storage))
    {
        p.opt.use_fp16_arithmetic = p.opt.use_fp16_storage && device->info.support_fp16_arithmetic();
        p.opt.use_cooperative_matrix = device->info.support_cooperative_matrix();
    }
    const bool w8a8 = gemm_w8a8(c.layer, pd);
    p.opt.use_int8_storage = c.precision == Precision::int8 || native_quantization(c.layer) || w8a8;
    if (w8a8)
    {
        p.opt.use_int8_inference = true;
        p.opt.use_int8_arithmetic = device->info.support_int8_arithmetic();
        p.opt.use_cooperative_matrix = device->info.support_int8_cooperative_matrix();
    }
    if ((p.opt.use_fp16_storage && !device->info.support_fp16_storage()) ||
        (p.opt.use_bf16_storage && !device->info.support_bf16_storage()) ||
        (p.opt.use_int8_storage && !device->info.support_int8_storage())) return skip("unsupported Vulkan device storage");
    if (p.op->load_param(pd) != 0) return fail("Vulkan load_param");
    if (!p.op->support_vulkan) return skip("unsupported Vulkan parameters");
    if (c.precision == Precision::int8 && !native_quantization(c.layer) && !p.op->support_int8_storage &&
        !named(c.layer, {"Flatten", "Padding", "MemoryData", "Noop", "Split", "DeepCopy"})) return skip("no Vulkan INT8 shader for these parameters");
    for (const Mat& weight : c.weights)
        if (weight.empty()) return fail("Vulkan host weights");
    apply_shape_hint(c, *p.op);
    if (!p.prepare(c.weights)) return fail("Vulkan model or pipeline");
    if (!p.op->support_vulkan) return skip("unsupported Vulkan pipeline");
    {
        Option upload = p.opt;
        upload.blob_vkallocator = upload.workspace_vkallocator = &weight_gpu;
        upload.staging_vkallocator = &weight_staging;
        VkTransfer cmd(device);
        if (p.op->upload_model(cmd, upload) != 0 || cmd.submit_and_wait() != 0) return fail("Vulkan model upload");
    }
    std::vector<VkMat> inputs(c.inputs.size());
    {
        VkCompute cmd(device);
        const size_t populated = populated_inputs(c.layer, c.params, c.inputs);
        for (size_t i = 0; i < populated; ++i)
        {
            const Mat& input = c.inputs[i];
            if (input.empty()) return fail("Vulkan host input");
            if (p.op->support_vulkan_packing && c.precision != Precision::int8 && !native_quantization(c.layer) &&
                !cast && std::string_view(c.layer) != "Packing")
                cmd.record_upload(input, inputs[i], p.opt);
            else
                cmd.record_clone(input, inputs[i], p.opt);
            if (inputs[i].empty()) return fail("Vulkan input upload");
        }
        if (cmd.submit_and_wait() != 0) return fail("Vulkan input submission");
    }
    const bool inplace = use_inplace(c, *p.op);
    if (p.op->one_blob_only && (inputs.size() != 1 || c.reference.size() != 1)) return fail("Vulkan input/output count");
    if (c.options.path == Path::inplace && !inplace) return skip("no Vulkan inplace path");
    const int samples = c.options.benchmark ? repeats : 0;
    double total = 0;
    for (int i = 0; i <= samples; ++i)
    {
        std::vector<VkMat> out(c.reference.size());
        if (inplace)
        {
            out.resize(inputs.size());
            VkCompute reset(device);
            for (size_t j = 0; j < inputs.size(); ++j)
                reset.record_clone(inputs[j], out[j], p.opt);
            if (reset.submit_and_wait() != 0) return fail("Vulkan inplace input reset");
        }
        VkCompute cmd(device);
        int ret;
        if (inplace)
            ret = p.op->one_blob_only ? p.op->forward_inplace(out[0], cmd, p.opt) : p.op->forward_inplace(out, cmd, p.opt);
        else
            ret = p.op->one_blob_only ? p.op->forward(inputs[0], out[0], cmd, p.opt) : p.op->forward(inputs, out, cmd, p.opt);
        if (ret != 0) return fail("Vulkan forward");
        const auto start = std::chrono::steady_clock::now();
        if (cmd.submit_and_wait() != 0) return fail("Vulkan submission");
        const auto end = std::chrono::steady_clock::now();
        if (i > 0) total += std::chrono::duration<double, std::milli>(end - start).count();
        if (i != 0 && i != samples) continue;
        if (out.size() != c.reference.size()) return fail("Vulkan output count");
        for (size_t j = 0; j < out.size(); ++j)
        {
            if (out[j].empty()) return fail("empty Vulkan output");
            Mat host;
            VkCompute download(device);
            download.record_clone(out[j], host, p.opt);
            if (download.submit_and_wait() != 0) return fail("Vulkan readback");
            if (host.elempack != c.reference[j].elempack)
            {
                Mat unpacked;
                convert_packing(host, unpacked, c.reference[j].elempack, fp32_options());
                host = unpacked;
            }
            if (!matches(host, c.reference[j], c))
                return fail("Vulkan output differs from CPU");
        }
    }
    return {Status::passed, samples ? total / samples : 0, nullptr};
}

} // namespace cuda_test
#endif // NCNN_VULKAN
#endif // NCNN_CUDA
