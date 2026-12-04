// Copyright 2026 GIBEREZ
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "sdpa_perf_cases.h"

static void perf_sdpa_generic(int head_dim, int value_dim, int num_heads, int num_kv_heads, int src_seqlen,
                              int dst_seqlen, int attn_mask, float scale)
{
    ncnn::ParamDict pd;
    pd.set(5, attn_mask);
    pd.set(6, scale);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = PerfMat(head_dim, src_seqlen, num_heads);
    inputs[1] = PerfMat(head_dim, dst_seqlen, num_kv_heads);
    inputs[2] = PerfMat(value_dim, dst_seqlen, num_kv_heads);
    if (attn_mask)
        inputs.push_back(PerfMat(dst_seqlen, src_seqlen, num_heads));

    perf_layer("SDPA", pd, weights, inputs, 1,
               "head_dim=%d value_dim=%d heads=%d kv_heads=%d src=%d dst=%d mask=%d scale=%.6f",
               head_dim, value_dim, num_heads, num_kv_heads, src_seqlen, dst_seqlen, attn_mask, scale);
}

static void perf_sdpa_kvcache(int head_dim, int value_dim, int num_heads, int num_kv_heads, int past_seqlen,
                              int cur_seqlen)
{
    ncnn::ParamDict pd;
    pd.set(7, 1);

    std::vector<ncnn::Mat> weights(0);
    std::vector<ncnn::Mat> inputs(5);
    inputs[0] = PerfMat(head_dim, cur_seqlen, num_heads);
    inputs[1] = PerfMat(head_dim, cur_seqlen, num_kv_heads);
    inputs[2] = PerfMat(value_dim, cur_seqlen, num_kv_heads);
    inputs[3] = PerfMat(head_dim, past_seqlen, num_kv_heads);
    inputs[4] = PerfMat(value_dim, past_seqlen, num_kv_heads);

    perf_layer("SDPA", pd, weights, inputs, 3,
               "kvcache head_dim=%d value_dim=%d heads=%d kv_heads=%d past=%d cur=%d",
               head_dim, value_dim, num_heads, num_kv_heads, past_seqlen, cur_seqlen);
}

int main()
{
    // H3: 128-wide heads, 56 heads, self attention with the default scale and no mask.
    perf_sdpa_generic(128, 128, 56, 56, 56, 56, 0, 0.f);
    perf_sdpa_generic(128, 128, 56, 56, 128, 128, 0, 0.f);

    // General MHA, GQA and decode/cross-attention layouts.
    perf_sdpa_generic(128, 128, 32, 8, 64, 256, 0, 0.f);
    perf_sdpa_generic(128, 128, 8, 8, 1, 129, 0, 0.f);
    perf_sdpa_generic(64, 64, 8, 8, 1, 2048, 0, 0.f);
    perf_sdpa_generic(64, 96, 14, 2, 37, 97, 1, 0.125f);

    perf_sdpa_kvcache(128, 128, 8, 8, 128, 1);

    for (const SDPAPerfShape& shape : sdpa_decode_shapes)
        perf_sdpa_generic(shape.head_dim, shape.value_dim, shape.heads, shape.kv_heads, 1, shape.seqlen, 0, 0.f);
    for (const SDPAPerfShape& shape : sdpa_prefill_shapes)
        perf_sdpa_generic(shape.head_dim, shape.value_dim, shape.heads, shape.kv_heads, shape.seqlen, shape.seqlen, 0, 0.f);

    return 0;
}
