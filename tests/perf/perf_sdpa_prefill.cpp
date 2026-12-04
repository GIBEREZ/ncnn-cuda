// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "perfutil.h"
#include "sdpa_perf_cases.h"

static void perf_sdpa_prefill(int head_dim, int value_dim, int num_heads, int num_kv_heads, int src_seqlen)
{
    ncnn::ParamDict pd;
    pd.set(5, 0);   // attn_mask = 0
    pd.set(6, 0.f); // scale = 0

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> inputs(3);
    inputs[0] = PerfMat(head_dim, src_seqlen, num_heads);
    inputs[1] = PerfMat(head_dim, src_seqlen, num_kv_heads);
    inputs[2] = PerfMat(value_dim, src_seqlen, num_kv_heads);

    perf_layer("SDPA", pd, weights, inputs, 1,
               "head_dim=%d value_dim=%d heads=%d kv_heads=%d seqlen=%d",
               head_dim, value_dim, num_heads, num_kv_heads, src_seqlen);
}

int main()
{
    for (const SDPAPerfShape& shape : sdpa_prefill_shapes)
        perf_sdpa_prefill(shape.head_dim, shape.value_dim, shape.heads, shape.kv_heads, shape.seqlen);

    return 0;
}
