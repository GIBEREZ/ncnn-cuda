// Copyright 2019 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "normalize_vulkan.h"

#include "layer_shader_type.h"

#include <stdint.h>

namespace ncnn {

Normalize_vulkan::Normalize_vulkan()
{
    support_vulkan = true;
    support_vulkan_packing = true;

    scale_term_cached = 1;
    scale_data_0_cached = 1.f;
}

int Normalize_vulkan::create_pipeline(const Option& opt)
{
    if (!across_spatial && !across_channel)
        return 0;

    if (!scale_data.empty())
    {
        scale_data_0_cached = scale_data_size >= 1 ? scale_data[0] : 1.f;
        scale_term_cached = (scale_data_size == 1 && scale_data_0_cached == 1.f) ? 0 : 1;
    }

    const bool shared = channel_shared || scale_data_size == 1;
    const Mat& shape = top_shapes.empty() ? Mat() : top_shapes[0];

    const bool use_normalize_fused = resolve_vulkan_variant_mode(opt.use_vulkan_fused_ops, "NCNN_VULKAN_ENABLE_NORMALIZE_FUSED", "NCNN_VULKAN_DISABLE_NORMALIZE_FUSED");

    // fused pipeline matching the configured normalization mode, for pack1 and pack4
    if (use_normalize_fused)
    {
        // 0 spatial (across_spatial=1, across_channel=0), 1 channel (0, 1), 2 both (1, 1)
        const int kind = (across_spatial && across_channel) ? 2 : (across_spatial ? 0 : 1);

        static const int fused_shader_ids[3][2] = {
            {LayerShaderType::normalize_fused_spatial, LayerShaderType::normalize_fused_spatial_pack4},
            {LayerShaderType::normalize_fused_channel, LayerShaderType::normalize_fused_channel_pack4},
            {LayerShaderType::normalize_fused_both, LayerShaderType::normalize_fused_both_pack4},
        };

        const uint32_t max_inv = vkdev->info.max_workgroup_invocations();
        const int req_ls = (int)std::min((uint32_t)128, max_inv);

        const uint32_t support_subgroup_ops = vkdev->info.support_subgroup_ops();
        const uint32_t required_subgroup_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
        Option opt_pipeline = opt;
        opt_pipeline.use_subgroup_ops = opt.use_subgroup_ops && (support_subgroup_ops & required_subgroup_ops) == required_subgroup_ops;

        for (int pack_idx = 0; pack_idx < 2; pack_idx++)
        {
            pipeline_fused[pack_idx].reset(new Pipeline(vkdev));
            Pipeline* pipeline = pipeline_fused[pack_idx].get();

            pipeline->set_local_size_xyz(req_ls, 1, 1);
            const int ls = (int)pipeline->local_size_x();

            std::vector<vk_specialization_type> specializations(6);
            specializations[0].i = ls;
            specializations[1].f = eps;
            specializations[2].i = eps_mode;
            specializations[3].i = shared ? 1 : 0;
            specializations[4].i = scale_term_cached;
            specializations[5].f = shared ? scale_data_0_cached : 1.f;

            int ret = pipeline->create(fused_shader_ids[kind][pack_idx], opt_pipeline, specializations);
            if (ret != 0)
            {
                pipeline_fused[pack_idx].reset();
            }
        }
    }
    else
    {
        pipeline_fused[0].reset();
        pipeline_fused[1].reset();
    }

    // legacy fallback pipelines, for pack1 and pack4
    for (int pack_idx = 0; pack_idx < 2; pack_idx++)
    {
        {
            pipeline_normalize_reduce_sum4_fp16_to_fp32[pack_idx].reset(new Pipeline(vkdev));
            Pipeline* pipeline = pipeline_normalize_reduce_sum4_fp16_to_fp32[pack_idx].get();

            pipeline->set_local_size_xyz(4, 4, 4);

            std::vector<vk_specialization_type> specializations(2);
            specializations[0].i = across_spatial;
            specializations[1].i = across_channel;

            int ret = pipeline->create(pack_idx == 0 ? LayerShaderType::normalize_reduce_sum4_fp16_to_fp32 : LayerShaderType::normalize_reduce_sum4_fp16_to_fp32_pack4, opt, specializations);
            if (ret != 0)
            {
                pipeline_normalize_reduce_sum4_fp16_to_fp32[pack_idx].reset();
                return ret;
            }
        }

        for (int i = 0; i < 2; i++)
        {
            pipeline_normalize_reduce_sum4_fp32[pack_idx][i].reset(new Pipeline(vkdev));
            Pipeline* pipeline = pipeline_normalize_reduce_sum4_fp32[pack_idx][i].get();

            pipeline->set_local_size_xyz(4, 4, 4);

            std::vector<vk_specialization_type> specializations(2);
            specializations[0].i = across_spatial;
            specializations[1].i = across_channel;

            int ret = pipeline->create(pack_idx == 0 ? LayerShaderType::normalize_reduce_sum4_fp32 : LayerShaderType::normalize_reduce_sum4_fp32_pack4, opt, specializations);
            if (ret != 0)
            {
                pipeline_normalize_reduce_sum4_fp32[pack_idx][i].reset();
                return ret;
            }
        }

        {
            pipeline_normalize_coeffs[pack_idx].reset(new Pipeline(vkdev));
            Pipeline* pipeline = pipeline_normalize_coeffs[pack_idx].get();

            int coeffs_size = 0;
            if (across_spatial && across_channel)
                coeffs_size = 1;
            else if (shape.dims != 0 && !(pack_idx == 0 && shape.dims <= 2 && shape.elempack == 4))
                coeffs_size = across_spatial ? shape.c : shape.w * shape.h * shape.d;

            std::vector<vk_specialization_type> specializations(4 + 2);
            specializations[0].i = across_spatial;
            specializations[1].i = across_channel;
            specializations[2].f = eps;
            specializations[3].i = eps_mode;
            specializations[4 + 0].i = 0;
            specializations[4 + 1].i = 0;

            Mat local_size_xyz(coeffs_size ? std::min(64, coeffs_size) : 64, 1, 1, (void*)0);
            pipeline->set_optimal_local_size_xyz(local_size_xyz);

            int ret = pipeline->create(pack_idx == 0 ? LayerShaderType::normalize_coeffs : LayerShaderType::normalize_coeffs_pack4, opt, specializations);
            if (ret != 0)
            {
                pipeline_normalize_coeffs[pack_idx].reset();
                return ret;
            }
        }

        {
            pipeline_normalize_norm[pack_idx].reset(new Pipeline(vkdev));
            Pipeline* pipeline = pipeline_normalize_norm[pack_idx].get();

            pipeline->set_local_size_xyz(4, 4, 4);

            std::vector<vk_specialization_type> specializations(10);
            specializations[0].i = across_spatial;
            specializations[1].i = across_channel;
            specializations[2].i = shared ? 1 : 0;
            specializations[3].i = scale_term_cached;
            specializations[4].f = shared ? scale_data_0_cached : 1.f;
            for (int k = 0; k < 5; k++)
            {
                specializations[5 + k].i = 0;
            }

            int ret = pipeline->create(pack_idx == 0 ? LayerShaderType::normalize_norm : LayerShaderType::normalize_norm_pack4, opt, specializations);
            if (ret != 0)
            {
                pipeline_normalize_norm[pack_idx].reset();
                return ret;
            }
        }
    }

    return 0;
}

int Normalize_vulkan::destroy_pipeline(const Option& /*opt*/)
{
    pipeline_fused[0].reset();
    pipeline_fused[1].reset();

    for (int i = 0; i < 2; i++)
    {
        pipeline_normalize_reduce_sum4_fp16_to_fp32[i].reset();
        pipeline_normalize_reduce_sum4_fp32[i][0].reset();
        pipeline_normalize_reduce_sum4_fp32[i][1].reset();
        pipeline_normalize_coeffs[i].reset();
        pipeline_normalize_norm[i].reset();
    }

    return 0;
}

int Normalize_vulkan::upload_model(VkTransfer& cmd, const Option& opt)
{
    if (!across_spatial && !across_channel)
        return 0;

    if (!scale_data.empty())
    {
        scale_data_0_cached = scale_data_size >= 1 ? scale_data[0] : 1.f;
        scale_term_cached = (scale_data_size == 1 && scale_data_0_cached == 1.f) ? 0 : 1;
    }

    if (!channel_shared && scale_data_size > 1)
    {
        cmd.record_upload(scale_data, scale_data_gpu, opt);

        if (opt.lightmode)
            scale_data.release();
    }

    return 0;
}

int Normalize_vulkan::forward_legacy(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    if (!across_spatial && !across_channel)
        return 0;

    const int elempack = bottom_top_blob.elempack;
    const int pack_idx = elempack == 4 ? 1 : 0;
    const int h = bottom_top_blob.h * bottom_top_blob.d;

    // reduce square sum
    VkMat sqsum_workspace = bottom_top_blob;
    {
        const Pipeline* pipeline = pipeline_normalize_reduce_sum4_fp16_to_fp32[pack_idx].get();
        if (!pipeline)
            return -1;

        int pb = 0;
        for (;;)
        {
            int size = sqsum_workspace.w * sqsum_workspace.h * sqsum_workspace.d;
            int reduced_w = size;
            int reduced_c = sqsum_workspace.c;

            if (across_spatial && across_channel)
            {
                reduced_w = (size + 1) / 2;
                reduced_c = (sqsum_workspace.c + 1) / 2;
            }
            else if (across_spatial)
            {
                reduced_w = (size + 3) / 4;
            }
            else // across_channel
            {
                reduced_c = (sqsum_workspace.c + 3) / 4;
            }

            // store the final sums contiguously for in-place coeffs
            const bool last = (!across_spatial || reduced_w == 1) && (!across_channel || reduced_c == 1);
            VkMat sqsum_workspace_reduced;
            if (last)
                sqsum_workspace_reduced.create(reduced_w * reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);
            else
                sqsum_workspace_reduced.create(reduced_w, 1, reduced_c, 4u * elempack, elempack, opt.workspace_vkallocator);
            if (sqsum_workspace_reduced.empty())
                return -100;

            std::vector<VkMat> bindings(2);
            bindings[0] = sqsum_workspace;
            bindings[1] = sqsum_workspace_reduced;

            std::vector<vk_constant_type> constants(8);
            constants[0].i = size;
            constants[1].i = 1;
            constants[2].i = sqsum_workspace.c;
            constants[3].i = (int)sqsum_workspace.cstep;
            constants[4].i = reduced_w;
            constants[5].i = 1;
            constants[6].i = reduced_c;
            constants[7].i = last ? reduced_w : (int)sqsum_workspace_reduced.cstep;

            VkMat dispatcher;
            dispatcher.w = reduced_w;
            dispatcher.h = 1;
            dispatcher.c = reduced_c;
            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

            sqsum_workspace = sqsum_workspace_reduced;
            if (last)
                break;

            pipeline = pipeline_normalize_reduce_sum4_fp32[pack_idx][pb % 2].get();
            if (!pipeline)
                return -1;
            pb++;
        }
    }

    // compute coeffs in-place
    {
        const Pipeline* pipeline = pipeline_normalize_coeffs[pack_idx].get();
        if (!pipeline)
            return -1;

        std::vector<VkMat> bindings(1);
        bindings[0] = sqsum_workspace;

        std::vector<vk_constant_type> constants(2);
        constants[0].i = bottom_top_blob.dims;
        constants[1].i = sqsum_workspace.w;

        cmd.record_pipeline(pipeline, bindings, constants, sqsum_workspace);
    }

    // norm
    {
        const Pipeline* pipeline = pipeline_normalize_norm[pack_idx].get();
        if (!pipeline)
            return -1;

        std::vector<VkMat> bindings(3);
        bindings[0] = bottom_top_blob;
        bindings[1] = sqsum_workspace;
        bindings[2] = scale_data_gpu;

        std::vector<vk_constant_type> constants(5);
        constants[0].i = std::min(3, bottom_top_blob.dims);
        constants[1].i = bottom_top_blob.w;
        constants[2].i = h;
        constants[3].i = bottom_top_blob.c;
        constants[4].i = (int)bottom_top_blob.cstep;

        cmd.record_pipeline(pipeline, bindings, constants, bottom_top_blob);
    }

    return 0;
}

int Normalize_vulkan::forward_inplace(VkMat& bottom_top_blob, VkCompute& cmd, const Option& opt) const
{
    const int w = bottom_top_blob.w;
    const int h = bottom_top_blob.h * bottom_top_blob.d;
    const int size = w * h;
    const int elempack = bottom_top_blob.elempack;

    if (!across_spatial && !across_channel)
        return 0;

    if (elempack != 1 && elempack != 4)
        return forward_legacy(bottom_top_blob, cmd, opt);

    // Pack4 shaders treat pack lanes as independent channels; for dims <= 2, lanes are
    // spatial positions and c == 1, so run the exact pack1 path and repack.
    if (elempack == 4 && bottom_top_blob.dims <= 2)
    {
        Option opt_ws = opt;
        opt_ws.blob_vkallocator = opt.workspace_vkallocator;
        VkMat unpacked;
        vkdev->convert_packing(bottom_top_blob, unpacked, 1, cmd, opt_ws);
        if (unpacked.empty())
            return -100;

        int ret = forward_inplace(unpacked, cmd, opt_ws);
        if (ret != 0)
            return ret;

        VkMat repacked;
        vkdev->convert_packing(unpacked, repacked, 4, cmd, opt);
        if (repacked.empty())
            return -100;

        bottom_top_blob = repacked;
        return 0;
    }

    const int pack_idx = elempack == 4 ? 1 : 0;

    if (across_spatial && !across_channel)
    {
        // huge spatial extent with very few channels starves SMs with one WG per channel
        if (size > 8192 && bottom_top_blob.c < 16)
            return forward_legacy(bottom_top_blob, cmd, opt);

        // one workgroup per channel plane (or pack4 group): single dispatch, no workspace
        const Pipeline* pipeline = pipeline_fused[pack_idx].get();
        if (pipeline)
        {
            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_top_blob;
            bindings[1] = scale_data_gpu;

            std::vector<vk_constant_type> constants(3);
            constants[0].i = size;
            constants[1].i = (int)bottom_top_blob.cstep;
            constants[2].i = bottom_top_blob.c;

            VkMat dispatcher;
            dispatcher.w = (int)pipeline->local_size_x();
            dispatcher.h = 1;
            dispatcher.c = bottom_top_blob.c;

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
            return 0;
        }
        return forward_legacy(bottom_top_blob, cmd, opt);
    }

    if (!across_spatial && across_channel)
    {
        // normalize across channels per spatial position: single dispatch, no workspace
        const Pipeline* pipeline = pipeline_fused[pack_idx].get();
        if (pipeline && !vkdev->info.prefer_shader_local_memory() && size < (int)bottom_top_blob.c * 2
                && bottom_top_blob.c / (size > 0 ? size : 1) < 32)
        {
            return forward_legacy(bottom_top_blob, cmd, opt);
        }
        if (pipeline)
        {
            std::vector<VkMat> bindings(2);
            bindings[0] = bottom_top_blob;
            bindings[1] = scale_data_gpu;

            std::vector<vk_constant_type> constants(4);
            constants[0].i = size;
            constants[1].i = (int)bottom_top_blob.cstep;
            constants[2].i = bottom_top_blob.c;

            VkMat dispatcher;
            if (size < (int)bottom_top_blob.c * 2 && size >= 1)
            {
                // tiny spatial, large C: one WG per spatial position reducing over C
                constants[3].i = 1;
                dispatcher.w = size * (int)pipeline->local_size_x();
                dispatcher.h = 1;
                dispatcher.c = 1;
            }
            else
            {
                // one lane per spatial position looping C (coalesced along spatial positions)
                constants[3].i = 0;
                dispatcher.w = size;
                dispatcher.h = 1;
                dispatcher.c = 1;
            }

            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
            return 0;
        }
        return forward_legacy(bottom_top_blob, cmd, opt);
    }

    // both across_spatial and across_channel: 2-stage reduce + fused apply with fp32 scale
    const Pipeline* pipeline = pipeline_fused[pack_idx].get();
    if (pipeline)
    {
        int s_by_size = (int)(((uint64_t)size + 8191u) / 8192u);
        int s_by_c = std::max(1, 2048 / std::max(1, bottom_top_blob.c));
        int splits = std::max(1, std::min(s_by_size, s_by_c));
        splits = std::max(1, std::min(splits, size));

        const int64_t part_total = (int64_t)bottom_top_blob.c * splits;
        // each apply workgroup sums all part_total partials (O(part_total^2) total reads);
        // fall back to forward_legacy's linear reduction when part_total is large
        if (part_total > 0 && part_total <= 2048)
        {
            VkMat partial_ws((int)part_total, 4u, 1, opt.workspace_vkallocator);
            if (partial_ws.empty())
                return -100;

            std::vector<VkMat> bindings(3);
            bindings[0] = bottom_top_blob;
            bindings[1] = partial_ws;
            bindings[2] = scale_data_gpu;

            std::vector<vk_constant_type> constants(5);
            constants[0].i = size;
            constants[1].i = (int)bottom_top_blob.cstep;
            constants[2].i = bottom_top_blob.c;
            constants[3].i = splits;
            constants[4].i = 0;

            const int ls = (int)pipeline->local_size_x();
            VkMat dispatcher;
            dispatcher.w = ls;
            dispatcher.h = splits;
            dispatcher.c = bottom_top_blob.c;
            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);

            constants[4].i = 1;
            dispatcher.w = ls;
            dispatcher.h = splits;
            dispatcher.c = bottom_top_blob.c;
            cmd.record_pipeline(pipeline, bindings, constants, dispatcher);
            return 0;
        }
    }

    return forward_legacy(bottom_top_blob, cmd, opt);
}

} // namespace ncnn
