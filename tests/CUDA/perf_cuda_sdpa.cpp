// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "perf_CUDA_util.h"

#if NCNN_CUDA
namespace perf_cuda_sdpa {

enum MaskType
{
    Causal,
    SharedBias,
    HeadBias
};

static ncnn::Mat make_mask(int tokens, int past, int heads, MaskType type)
{
    const int length = past + tokens;
    if (type == HeadBias)
        return layer_perf::make_input(ncnn::Mat(length, tokens, heads), 0.75f, -0.25f, 43);
    if (type == SharedBias)
        return layer_perf::make_input(ncnn::Mat(length, tokens), 0.75f, -0.25f, 43);

    // Match benchncnn_llm. All past tokens and the current position are visible.
    ncnn::Mat mask(length, tokens);
    for (int i = 0; i < tokens; i++)
    {
        float* row = mask.row(i);
        for (int j = 0; j < length; j++)
            row[j] = j <= past + i ? 0.f : -10000.f;
    }
    return mask;
}

static void perf_sdpa(int head_dim, int value_dim, int heads, int kv_heads, int tokens, int past, MaskType mask_type, float scale = 0.f)
{
    ncnn::ParamDict pd;
    pd.set(5, 1); // attn_mask
    pd.set(6, scale);
    pd.set(7, 1); // kv_cache

    std::vector<ncnn::Mat> weights;
    std::vector<ncnn::Mat> inputs(6);
    inputs[0] = layer_perf::make_input(ncnn::Mat(head_dim, tokens, heads), 0.75f, 0.f, 3);
    inputs[1] = layer_perf::make_input(ncnn::Mat(head_dim, tokens, kv_heads), 0.75f, 0.f, 17);
    inputs[2] = layer_perf::make_input(ncnn::Mat(value_dim, tokens, kv_heads), 1.f, 0.f, 31);
    inputs[3] = make_mask(tokens, past, heads, mask_type);
    if (past > 0)
    {
        inputs[4] = layer_perf::make_input(ncnn::Mat(head_dim, past, kv_heads), 0.75f, 0.f, 59);
        inputs[5] = layer_perf::make_input(ncnn::Mat(value_dim, past, kv_heads), 1.f, 0.f, 73);
    }

    // Each sample appends to the same history and checks attention, K and V.
    const char* stage = past == 0 ? "prefill" : tokens == 1 ? "decode" : "chunk";
    const char* mask = mask_type == Causal ? "causal" : mask_type == HeadBias ? "per-head" : "shared";
    perf_layer("SDPA", pd, weights, inputs, 3, "%s mask=%s kv_cache=1 past=%d tokens=%d scale=%g",
               stage, mask, past, tokens, scale);
}

int run(const bool enabled[4])
{
    return layer_perf::for_precisions(enabled, [] {
        // Qwen3 0.6B decoder geometry, including the explicit model scale.
        perf_sdpa(128, 128, 16, 8, 128, 0, Causal, 0.0883883f);
        perf_sdpa(128, 128, 16, 8, 33, 128, Causal, 0.0883883f);
        perf_sdpa(128, 128, 16, 8, 1, 161, Causal, 0.0883883f);

        // GQA with four or eight queries per KV head and partial final tiles.
        perf_sdpa(128, 128, 32, 8, 1, 8191, Causal);
        perf_sdpa(128, 128, 32, 4, 1, 4096, SharedBias);
        perf_sdpa(128, 128, 32, 8, 1, 2048, HeadBias);

        // Finite additive masks are not causal, including on multi-token chunks.
        perf_sdpa(64, 64, 8, 2, 65, 0, SharedBias);
        perf_sdpa(64, 64, 8, 2, 17, 257, HeadBias);
        perf_sdpa(80, 96, 14, 2, 1, 520, HeadBias);
    });
}

} // namespace perf_cuda_sdpa

int main()
{
    return perf_cuda_sdpa::run(layer_perf::enabled_precisions());
}
#endif // NCNN_CUDA
