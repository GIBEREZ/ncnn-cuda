// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "benchmark.h"
#include "cpu.h"
#include "datareader.h"
#include "gpu.h"
#include "layer.h"
#include "layer_type.h"
#include "net.h"

#if NCNN_VULKAN
#include "command.h"
#endif // NCNN_VULKAN

#if NCNN_CUDA
#include <algorithm>
#include <cmath>
#include "command.h"
#include "layer/gemm.h"
#include "layer/rmsnorm.h"
#endif // NCNN_CUDA

#include "benchncnn_llm_param_data.h"

#ifndef NCNN_SIMPLESTL
#include <vector>
#endif

class DataReaderFromEmpty : public ncnn::DataReader
{
public:
    virtual int scan(const char* /*format*/, void* /*p*/) const
    {
        return 0;
    }

    virtual size_t read(void* buf, size_t size) const
    {
        memset(buf, 0, size);
        return size;
    }
};

static int g_warmup_loop_count = 8;
static int g_loop_count = 4;
static bool g_enable_cooling_down = true;

static ncnn::UnlockedPoolAllocator g_blob_pool_allocator;
static ncnn::PoolAllocator g_workspace_pool_allocator;

#if NCNN_VULKAN
static ncnn::VulkanDevice* g_vkdev = 0;
static ncnn::VkAllocator* g_blob_vkallocator = 0;
static ncnn::VkAllocator* g_staging_vkallocator = 0;
#endif // NCNN_VULKAN

struct CacheIndexes
{
    std::vector<int> input_indexes;
    std::vector<int> output_indexes;
};

struct ModelConfig
{
    const char* name;
    const char* decoder_param_data;
    const char* proj_out_param_data;
    int hidden_size;
    int rope_half_dim;
};

struct WeightConfig
{
    int quantize_term;
    const char* suffix;
};

#if NCNN_WEIGHT_QUANT
static void make_wq_param(const char* param_data, int quantize_term, std::vector<char>& param_data_wq)
{
    char wq_param[32];
    const size_t wq_param_size = snprintf(wq_param, sizeof(wq_param), " 18=%d", quantize_term);

    const char* line = param_data;
    while (*line)
    {
        const char* line_end = strchr(line, '\n');
        if (!line_end)
            line_end = line + strlen(line);

        size_t len = line_end - line;
        if (len > 0 && line[len - 1] == '\r')
            len--;

        const bool gemm = strncmp(line, "Gemm ", 5) == 0;
        const size_t offset = param_data_wq.size();
        param_data_wq.resize(offset + len + (gemm ? wq_param_size : 0));
        memcpy(param_data_wq.data() + offset, line, len);
        if (gemm)
            memcpy(param_data_wq.data() + offset + len, wq_param, wq_param_size);

        param_data_wq.push_back('\n');
        line = *line_end ? line_end + 1 : line_end;
    }

    param_data_wq.push_back('\0');
}
#endif // NCNN_WEIGHT_QUANT

static void resolve_cache_indexes(const ncnn::Net& net, CacheIndexes& cache_indexes)
{
    const std::vector<ncnn::Layer*>& layers = net.layers();
    for (size_t i = 0; i < layers.size(); i++)
    {
        const ncnn::Layer* op = layers[i];

        if (op->typeindex == ncnn::LayerType::SDPA && op->tops.size() == 3)
        {
            cache_indexes.input_indexes.push_back(op->bottoms[op->bottoms.size() - 2]);
            cache_indexes.input_indexes.push_back(op->bottoms[op->bottoms.size() - 1]);
            cache_indexes.output_indexes.push_back(op->tops[op->tops.size() - 2]);
            cache_indexes.output_indexes.push_back(op->tops[op->tops.size() - 1]);
        }
    }
}

static void make_attention_mask(int cur_seqlen, int past_seqlen, ncnn::Mat& attention_mask)
{
    const int dst_seqlen = past_seqlen + cur_seqlen;

    attention_mask.create(dst_seqlen, cur_seqlen);
    attention_mask.fill(0.f);

    for (int i = 0; i < cur_seqlen; i++)
    {
        float* row = attention_mask.row(i);
        for (int j = past_seqlen + i + 1; j < dst_seqlen; j++)
        {
            row[j] = -10000.f;
        }
    }
}

static void make_rope_cache(int half_dim, int seqlen, ncnn::Mat& cos_cache, ncnn::Mat& sin_cache)
{
    cos_cache.create(half_dim, seqlen);
    sin_cache.create(half_dim, seqlen);

    cos_cache.fill(1.f);
    sin_cache.fill(0.f);
}

static int run_decoder_once(ncnn::Net& decoder, ncnn::Net& proj_out, const CacheIndexes& cache_indexes, const ncnn::Mat& token_embeds, const ncnn::Mat& attention_mask, const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache, std::vector<ncnn::Mat>& cache, ncnn::Allocator* kvcache_allocator, int kvcache_max_seqlen_hint)
{
    const int cur_seqlen = token_embeds.h;

    ncnn::Extractor ex = decoder.create_extractor();
    ex.set_kvcache_allocator(kvcache_allocator);
    ex.set_kvcache_max_seqlen_hint(kvcache_max_seqlen_hint);
    ex.input("in0", token_embeds);
    ex.input("in1", attention_mask);
    ex.input("in2", cos_cache);
    ex.input("in3", sin_cache);

    for (size_t i = 0; i < cache.size(); i++)
    {
        ex.input(cache_indexes.input_indexes[i], cache[i]);
        cache[i].release();
    }

    cache.resize(cache_indexes.output_indexes.size());
    for (size_t i = 0; i < cache_indexes.output_indexes.size(); i++)
    {
        int ret = ex.extract(cache_indexes.output_indexes[i], cache[i], 1);
        if (ret != 0)
            return ret;
    }

    ncnn::Mat hidden;
    int ret = ex.extract("out0", hidden);
    if (ret != 0)
        return ret;

    ncnn::Mat last_hidden = hidden;
    if (cur_seqlen > 1)
    {
        last_hidden = hidden.row_range(cur_seqlen - 1, 1).clone();
    }

    ncnn::Extractor ex2 = proj_out.create_extractor();
    ex2.input("in0", last_hidden);

    ncnn::Mat logits;
    return ex2.extract("out0", logits);
}

#if NCNN_VULKAN
static int run_decoder_once_vulkan(ncnn::Net& decoder, ncnn::Net& proj_out, const CacheIndexes& cache_indexes, const ncnn::Mat& token_embeds, const ncnn::Mat& attention_mask, const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache, std::vector<ncnn::VkMat>& cache, ncnn::VkAllocator* kvcache_vkallocator, int kvcache_max_seqlen_hint)
{
    const int cur_seqlen = token_embeds.h;

    ncnn::Extractor ex = decoder.create_extractor();
    ex.set_kvcache_vkallocator(kvcache_vkallocator);
    ex.set_kvcache_max_seqlen_hint(kvcache_max_seqlen_hint);
    ex.input("in0", token_embeds);
    ex.input("in1", attention_mask);
    ex.input("in2", cos_cache);
    ex.input("in3", sin_cache);

    for (size_t i = 0; i < cache.size(); i++)
    {
        ex.input(cache_indexes.input_indexes[i], cache[i]);
        cache[i].release();
    }

    ncnn::Mat hidden;
    int ret = ex.extract("out0", hidden);
    if (ret != 0)
        return ret;

    ncnn::VkCompute cmd(g_vkdev);
    cache.resize(cache_indexes.output_indexes.size());
    for (size_t i = 0; i < cache_indexes.output_indexes.size(); i++)
    {
        ret = ex.extract(cache_indexes.output_indexes[i], cache[i], cmd);
        if (ret != 0)
            return ret;
    }

    ret = cmd.submit_and_wait();
    if (ret != 0)
        return ret;

    ncnn::Mat last_hidden = hidden;
    if (cur_seqlen > 1)
    {
        last_hidden = hidden.row_range(cur_seqlen - 1, 1).clone();
    }

    ncnn::Extractor ex2 = proj_out.create_extractor();
    ex2.input("in0", last_hidden);

    ncnn::Mat logits;
    return ex2.extract("out0", logits);
}
#endif // NCNN_VULKAN

static int benchmark_cpu(ncnn::Net& decoder, ncnn::Net& proj_out, const CacheIndexes& cache_indexes, const ncnn::Mat& prefill_embeddings, const ncnn::Mat& prefill_attention_mask, const ncnn::Mat& prefill_cos_cache, const ncnn::Mat& prefill_sin_cache, const ncnn::Mat& decode_embedding, const ncnn::Mat& decode_attention_mask, const ncnn::Mat& decode_cos_cache, const ncnn::Mat& decode_sin_cache, ncnn::Allocator* kvcache_allocator, int kvcache_max_seqlen_hint, double& prefill_tps, double& decode_tps)
{
    double time_min = DBL_MAX;

    for (int i = 0; i < g_warmup_loop_count + g_loop_count; i++)
    {
        std::vector<ncnn::Mat> cache;

        double start = ncnn::get_current_time();
        int ret = run_decoder_once(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, cache, kvcache_allocator, kvcache_max_seqlen_hint);
        double end = ncnn::get_current_time();

        for (size_t j = 0; j < cache.size(); j++)
            cache[j].release();

        if (ret != 0)
            return ret;

        if (i >= g_warmup_loop_count)
        {
            const double time = end - start;
            if (time < time_min)
                time_min = time;
        }
    }

    prefill_tps = prefill_embeddings.h * 1000.0 / time_min;

    time_min = DBL_MAX;

    for (int i = 0; i < g_warmup_loop_count + g_loop_count; i++)
    {
        std::vector<ncnn::Mat> cache;

        int ret = run_decoder_once(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, cache, kvcache_allocator, kvcache_max_seqlen_hint);
        if (ret != 0)
        {
            for (size_t j = 0; j < cache.size(); j++)
                cache[j].release();
            return ret;
        }

        double start = ncnn::get_current_time();
        ret = run_decoder_once(decoder, proj_out, cache_indexes, decode_embedding, decode_attention_mask, decode_cos_cache, decode_sin_cache, cache, kvcache_allocator, kvcache_max_seqlen_hint);
        double end = ncnn::get_current_time();

        for (size_t j = 0; j < cache.size(); j++)
            cache[j].release();

        if (ret != 0)
            return ret;

        if (i >= g_warmup_loop_count)
        {
            const double time = end - start;
            if (time < time_min)
                time_min = time;
        }
    }

    decode_tps = 1000.0 / time_min;

    return 0;
}

#if NCNN_VULKAN
static int benchmark_vulkan(ncnn::Net& decoder, ncnn::Net& proj_out, const CacheIndexes& cache_indexes, const ncnn::Mat& prefill_embeddings, const ncnn::Mat& prefill_attention_mask, const ncnn::Mat& prefill_cos_cache, const ncnn::Mat& prefill_sin_cache, const ncnn::Mat& decode_embedding, const ncnn::Mat& decode_attention_mask, const ncnn::Mat& decode_cos_cache, const ncnn::Mat& decode_sin_cache, ncnn::VkAllocator* kvcache_vkallocator, int kvcache_max_seqlen_hint, double& prefill_tps, double& decode_tps)
{
    double time_min = DBL_MAX;

    for (int i = 0; i < g_warmup_loop_count + g_loop_count; i++)
    {
        std::vector<ncnn::VkMat> cache;

        double start = ncnn::get_current_time();
        int ret = run_decoder_once_vulkan(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, cache, kvcache_vkallocator, kvcache_max_seqlen_hint);
        double end = ncnn::get_current_time();

        for (size_t j = 0; j < cache.size(); j++)
            cache[j].release();

        if (ret != 0)
            return ret;

        if (i >= g_warmup_loop_count)
        {
            const double time = end - start;
            if (time < time_min)
                time_min = time;
        }
    }

    prefill_tps = prefill_embeddings.h * 1000.0 / time_min;

    time_min = DBL_MAX;

    for (int i = 0; i < g_warmup_loop_count + g_loop_count; i++)
    {
        std::vector<ncnn::VkMat> cache;

        int ret = run_decoder_once_vulkan(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, cache, kvcache_vkallocator, kvcache_max_seqlen_hint);
        if (ret != 0)
        {
            for (size_t j = 0; j < cache.size(); j++)
                cache[j].release();
            return ret;
        }

        double start = ncnn::get_current_time();
        ret = run_decoder_once_vulkan(decoder, proj_out, cache_indexes, decode_embedding, decode_attention_mask, decode_cos_cache, decode_sin_cache, cache, kvcache_vkallocator, kvcache_max_seqlen_hint);
        double end = ncnn::get_current_time();

        for (size_t j = 0; j < cache.size(); j++)
            cache[j].release();

        if (ret != 0)
            return ret;

        if (i >= g_warmup_loop_count)
        {
            const double time = end - start;
            if (time < time_min)
                time_min = time;
        }
    }

    decode_tps = 1000.0 / time_min;

    return 0;
}
#endif // NCNN_VULKAN

#if NCNN_CUDA
static int init_cuda(int gpu_device, bool bf16, ncnn::Option& opt)
{
    const cudaError_t status = cudaSetDevice(gpu_device);
    if (status != cudaSuccess)
    {
        fprintf(stderr, "failed to select CUDA device %d: %s\n", gpu_device, cudaGetErrorString(status));
        return -1;
    }

    const ncnn::CudaDevice* dev = ncnn::get_gpu_device_cuda(gpu_device);
    if (!dev || !dev->is_valid() || dev->info.device_index() != gpu_device)
    {
        fprintf(stderr, "failed to initialize CUDA device %d\n", gpu_device);
        return -1;
    }

    const ncnn::CudaGpuInfo& info = dev->info;
    if (bf16 && !info.support_bf16_storage())
    {
        fprintf(stderr, "CUDA device %d does not support BF16 storage\n", gpu_device);
        return -1;
    }

    // Match benchncnn's FP32 default. Q8_0 is selected by the Gemm weight format.
    opt.use_cuda = true;
    opt.cuda_device_index = gpu_device;
    opt.use_packing_layout = false;
    opt.use_fp16_uniform = false;
    opt.use_bf16_packed = false;
    opt.use_bf16_storage = bf16;
    opt.use_tf32_arithmetic = false;
    opt.use_int8_packed = opt.use_int8_uniform = false;
    opt.use_int8_storage = info.support_int8_storage();
    opt.use_int8_arithmetic = info.support_int8_arithmetic();

    fprintf(stderr, "[%d %s]  backend=CUDA  cc=%d.%d  sm-count=%d  storage=%s  tf32=0\n",
            gpu_device, info.device_name(), info.hw_compute_capability_major(), info.hw_compute_capability_minor(),
            info.hw_multiprocessor_count(), bf16 ? "BF16" : "FP32");
    return 0;
}

// Zero weights make RMSNorm with eps=0 divide by zero. For such decoders,
// synthesize unit gains and averaging projections without changing the graph.
class CudaLlmWeights : public ncnn::DataReader
{
public:
    CudaLlmWeights(const ncnn::Net& net, bool q8_0)
    {
        for (const ncnn::Layer* layer : net.layers())
        {
            if (layer->typeindex == ncnn::LayerType::RMSNorm)
            {
                const ncnn::RMSNorm* norm = static_cast<const ncnn::RMSNorm*>(layer);
                if (norm->affine)
                    blocks.push_back({Float, norm->affine_size * sizeof(float), 1.f});
            }
            if (layer->typeindex != ncnn::LayerType::Gemm)
                continue;

            // Built-in LLMs use transposed constant B. Q8_0 stores one FP16
            // scale per 32 packed values, after the optional bias.
            const ncnn::Gemm* gemm = static_cast<const ncnn::Gemm*>(layer);
            const size_t count = (size_t)gemm->constantN * gemm->constantK;
            const float weight = 1.f / gemm->constantK;
            if (q8_0)
                blocks.push_back({Packed, count, 0.f});
            else
            {
                blocks.push_back({Zero, 4, 0.f}); // FP32 tag
                blocks.push_back({Float, count * sizeof(float), weight});
            }
            if (gemm->constantC && gemm->constant_broadcast_type_C != -1)
            {
                blocks.push_back({Zero, 4, 0.f});
                blocks.push_back({Zero, gemm->constantN * sizeof(float), 0.f});
            }
            if (q8_0)
                blocks.push_back({Scale, count / 32 * sizeof(unsigned short), weight});
        }
    }

    size_t read(void* buf, size_t size) const override
    {
        if (next >= blocks.size() || blocks[next].bytes != size)
            return 0;

        const Block& b = blocks[next++];
        if (b.kind == Float)
            std::fill_n((float*)buf, size / sizeof(float), b.value);
        else if (b.kind == Scale)
            std::fill_n((unsigned short*)buf, size / sizeof(unsigned short), ncnn::float32_to_float16(b.value));
        else
            memset(buf, b.kind == Packed ? 1 : 0, size);
        return size;
    }

private:
    enum Kind { Zero, Float, Packed, Scale };
    struct Block
    {
        Kind kind;
        size_t bytes;
        float value;
    };

    std::vector<Block> blocks;
    mutable size_t next = 0;
};

static int run_decoder_once_cuda(ncnn::Net& decoder, ncnn::Net& proj_out, const CacheIndexes& cache_indexes, const ncnn::Mat& token_embeds, const ncnn::Mat& attention_mask, const ncnn::Mat& cos_cache, const ncnn::Mat& sin_cache, std::vector<ncnn::CudaMat>& cache, ncnn::CudaCompute& cmd, int kvcache_max_seqlen_hint, bool validate)
{
    ncnn::Extractor ex = decoder.create_extractor();
    ex.set_kvcache_max_seqlen_hint(kvcache_max_seqlen_hint);
    if (ex.input("in0", token_embeds) || ex.input("in1", attention_mask) || ex.input("in2", cos_cache) || ex.input("in3", sin_cache))
        return -1;

    const int cur_seqlen = token_embeds.h;
    const int past_seqlen = cache.empty() ? 0 : cache[0].h;
    for (size_t i = 0; i < cache.size(); i++)
    {
        int ret = ex.input(cache_indexes.input_indexes[i], cache[i]);
        if (ret != 0)
            return ret;
        cache[i].release();
    }

    ncnn::CudaMat hidden;
    int ret = ex.extract("out0", hidden, cmd);
    if (ret != 0)
        return ret;
    if (hidden.empty() || hidden.dims != 2 || hidden.w != token_embeds.w || hidden.h != cur_seqlen)
        return -1;

    cache.resize(cache_indexes.output_indexes.size());
    for (size_t i = 0; i < cache.size(); i++)
    {
        ret = ex.extract(cache_indexes.output_indexes[i], cache[i], cmd);
        if (ret != 0)
            return ret;
        if (cache[i].empty() || cache[i].h != past_seqlen + cur_seqlen)
        {
            fprintf(stderr, "invalid CUDA KV cache %zu: expected %d rows, got %d\n", i, past_seqlen + cur_seqlen, cache[i].h);
            return -1;
        }
    }

    // Keep the KV cache and the projection input on the decoder's stream.
    ncnn::CudaMat last_hidden;
    if (cur_seqlen > 1)
    {
        last_hidden.create(hidden.w, 1, hidden.elemsize, cmd.blob_allocator());
        if (last_hidden.empty())
            return -100;

        const size_t bytes = hidden.w * hidden.elemsize;
        const unsigned char* row = (const unsigned char*)hidden.gpu_data + (cur_seqlen - 1) * bytes;
        const ncnn::CudaMat* buffers[] = {&hidden, &last_hidden};
        ret = cmd.submit(buffers, 2, [&](cudaStream_t stream) {
            const cudaError_t err = cudaMemcpyAsync(last_hidden.gpu_data, row, bytes, cudaMemcpyDeviceToDevice, stream);
            if (err == cudaSuccess)
                return 0;
            fprintf(stderr, "CUDA last token copy failed: %s\n", cudaGetErrorString(err));
            return -1;
        });
        if (ret != 0)
            return ret;
    }

    ncnn::Extractor ex2 = proj_out.create_extractor();
    ret = ex2.input("in0", cur_seqlen > 1 ? last_hidden : hidden);
    if (ret != 0)
        return ret;

    ncnn::CudaMat logits_gpu;
    ret = ex2.extract("out0", logits_gpu, cmd);
    if (ret != 0)
        return ret;
    if (logits_gpu.empty() || logits_gpu.h != 1 || logits_gpu.c != 1)
        return -1;

    ncnn::Mat logits;
    ncnn::Mat hidden_cpu;
    if (validate)
        cmd.record_download(hidden, hidden_cpu, decoder.opt);
    cmd.record_download(logits_gpu, logits, proj_out.opt);
    ret = cmd.submit_and_wait();
    if (ret != 0)
        return ret;
    if (logits.empty() || logits.elemsize != sizeof(float))
        return -1;

    // Only the first warm-up of each phase reads back the hidden state.
    if (validate)
    {
        if (hidden_cpu.empty() || hidden_cpu.elemsize != sizeof(float))
            return -1;
        const ncnn::Mat* outputs[] = {&hidden_cpu, &logits};
        for (int j = 0; j < 2; j++)
        {
            const ncnn::Mat& out = *outputs[j];
            for (int i = 0; i < out.w * out.h; i++)
            {
                if (!std::isfinite(out[i]))
                {
                    fprintf(stderr, "non-finite CUDA %s %s at index %d\n", cur_seqlen > 1 ? "prefill" : "decode", j ? "logit" : "hidden state", i);
                    return -1;
                }
            }
        }
    }
    return 0;
}

static int benchmark_cuda(ncnn::Net& decoder, ncnn::Net& proj_out, const CacheIndexes& cache_indexes, const ncnn::Mat& prefill_embeddings, const ncnn::Mat& prefill_attention_mask, const ncnn::Mat& prefill_cos_cache, const ncnn::Mat& prefill_sin_cache, const ncnn::Mat& decode_embedding, const ncnn::Mat& decode_attention_mask, const ncnn::Mat& decode_cos_cache, const ncnn::Mat& decode_sin_cache, int kvcache_max_seqlen_hint, double& prefill_tps, double& decode_tps)
{
    if (cache_indexes.input_indexes.empty() || cache_indexes.input_indexes.size() != cache_indexes.output_indexes.size())
        return -1;

    ncnn::CudaCompute cmd(decoder.cuda_device());
    for (int phase = 0; phase < 2; phase++)
    {
        const bool decode = phase == 1;
        double time_min = DBL_MAX;
        for (int i = 0; i < g_warmup_loop_count + g_loop_count; i++)
        {
            std::vector<ncnn::CudaMat> cache;
            if (decode)
            {
                // Populate the cache outside the single-token decode timer.
                int ret = run_decoder_once_cuda(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, cache, cmd, kvcache_max_seqlen_hint, false);
                if (ret != 0)
                    return ret;
            }

            const double start = ncnn::get_current_time();
            int ret = run_decoder_once_cuda(decoder, proj_out, cache_indexes,
                                            decode ? decode_embedding : prefill_embeddings,
                                            decode ? decode_attention_mask : prefill_attention_mask,
                                            decode ? decode_cos_cache : prefill_cos_cache,
                                            decode ? decode_sin_cache : prefill_sin_cache,
                                            cache, cmd, kvcache_max_seqlen_hint, i == 0);
            const double elapsed = ncnn::get_current_time() - start;
            if (ret != 0)
                return ret;
            if (i >= g_warmup_loop_count && elapsed < time_min)
                time_min = elapsed;
        }

        if (decode)
            decode_tps = 1000.0 / time_min;
        else
            prefill_tps = prefill_embeddings.h * 1000.0 / time_min;
    }
    return 0;
}
#endif // NCNN_CUDA

static int load_net(ncnn::Net& net, const char* param_data, int quantize_term, const ncnn::Option& opt)
{
    net.opt = opt;

#if NCNN_VULKAN
    if (net.opt.use_vulkan_compute)
    {
        net.set_vulkan_device(g_vkdev);
    }
#endif // NCNN_VULKAN

#if NCNN_WEIGHT_QUANT
    std::vector<char> param_data_wq;
    if (quantize_term)
    {
        make_wq_param(param_data, quantize_term, param_data_wq);
        param_data = param_data_wq.data();
    }
#else
    (void)quantize_term;
#endif

    int ret = net.load_param_mem(param_data);
    if (ret != 0)
        return ret;

#if NCNN_CUDA
    if (opt.use_cuda)
    {
        if (!net.opt.use_cuda || !net.cuda_device() || net.cuda_device()->info.device_index() != opt.cuda_device_index)
        {
            fprintf(stderr, "failed to activate CUDA device %d\n", opt.cuda_device_index);
            return -1;
        }

        bool need_nonzero_weights = false;
        for (const ncnn::Layer* layer : net.layers())
        {
            if (layer->typeindex != ncnn::LayerType::Input && !layer->support_cuda)
            {
                fprintf(stderr, "CUDA unsupported for %s layer %s\n", layer->type.c_str(), layer->name.c_str());
                return -1;
            }
            if (layer->typeindex == ncnn::LayerType::RMSNorm && static_cast<const ncnn::RMSNorm*>(layer)->eps == 0.f)
                need_nonzero_weights = true;
        }
        if (need_nonzero_weights)
        {
            CudaLlmWeights weights(net, quantize_term == 900);
            return net.load_model(weights);
        }
    }
#endif // NCNN_CUDA

    DataReaderFromEmpty dr;
    return net.load_model(dr);
}

static int benchmark_model(const ModelConfig& config, const WeightConfig& weight, const ncnn::Option& opt)
{
    g_blob_pool_allocator.clear();
    g_workspace_pool_allocator.clear();

#if NCNN_VULKAN
    if (opt.use_vulkan_compute)
    {
        g_blob_vkallocator->clear();
        g_staging_vkallocator->clear();
    }
#endif // NCNN_VULKAN

    ncnn::Net decoder;
    int ret = load_net(decoder, config.decoder_param_data, weight.quantize_term, opt);
    if (ret != 0)
        return ret;

    ncnn::Net proj_out;
    ret = load_net(proj_out, config.proj_out_param_data, weight.quantize_term, opt);
    if (ret != 0)
        return ret;

    CacheIndexes cache_indexes;
    resolve_cache_indexes(decoder, cache_indexes);

    const int prefill_len = 256;

    ncnn::Mat prefill_embeddings(config.hidden_size, prefill_len);
    ncnn::Mat decode_embedding(config.hidden_size, 1);
    prefill_embeddings.fill(0.01f);
    decode_embedding.fill(0.01f);

    ncnn::Mat prefill_attention_mask;
    make_attention_mask(prefill_len, 0, prefill_attention_mask);
    ncnn::Mat prefill_cos_cache;
    ncnn::Mat prefill_sin_cache;
    make_rope_cache(config.rope_half_dim, prefill_len, prefill_cos_cache, prefill_sin_cache);

    ncnn::Mat decode_attention_mask;
    make_attention_mask(1, prefill_len, decode_attention_mask);
    ncnn::Mat decode_cos_cache;
    ncnn::Mat decode_sin_cache;
    make_rope_cache(config.rope_half_dim, 1, decode_cos_cache, decode_sin_cache);

    if (g_enable_cooling_down)
    {
        ncnn::sleep(10 * 1000);
    }

    double prefill_tps;
    double decode_tps;

#if NCNN_CUDA
    if (opt.use_cuda)
    {
        ret = benchmark_cuda(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, decode_embedding, decode_attention_mask, decode_cos_cache, decode_sin_cache, prefill_len + 1, prefill_tps, decode_tps);
    }
    else
#endif // NCNN_CUDA
#if NCNN_VULKAN
    if (opt.use_vulkan_compute)
    {
        ncnn::VkBlobAllocator kvcache_vkallocator(g_vkdev);
        ret = benchmark_vulkan(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, decode_embedding, decode_attention_mask, decode_cos_cache, decode_sin_cache, &kvcache_vkallocator, prefill_len + 1, prefill_tps, decode_tps);
    }
    else
#endif // NCNN_VULKAN
    {
        ncnn::UnlockedPoolAllocator kvcache_allocator;
        kvcache_allocator.set_size_compare_ratio(0.f);
        ret = benchmark_cpu(decoder, proj_out, cache_indexes, prefill_embeddings, prefill_attention_mask, prefill_cos_cache, prefill_sin_cache, decode_embedding, decode_attention_mask, decode_cos_cache, decode_sin_cache, &kvcache_allocator, prefill_len + 1, prefill_tps, decode_tps);
    }

    if (ret != 0)
        return ret;

    fprintf(stderr, "%*s%s  %12.2f  %12.2f\n", 30 - (int)strlen(weight.suffix), config.name, weight.suffix, prefill_tps, decode_tps);

    return 0;
}

static void show_usage()
{
    fprintf(stderr, "Usage: benchncnn_llm [loop count] [num threads] [powersave] [gpu device] [cooling down]\n");
#if NCNN_CUDA
    fprintf(stderr, "GPU indices select CUDA by default. Append bf16=1 for BF16 storage or backend=vulkan for a Vulkan build.\n");
#endif // NCNN_CUDA
}

int main(int argc, char** argv)
{
    int loop_count = 4;
    int num_threads = ncnn::get_physical_big_cpu_count();
    int powersave = 2;
    int gpu_device = -1;
    int cooling_down = 1;

    for (int i = 1; i < argc; i++)
    {
        if (argv[i][0] == '-' && argv[i][1] == 'h')
        {
            show_usage();
            return -1;
        }

        if (strcmp(argv[i], "--help") == 0)
        {
            show_usage();
            return -1;
        }
    }

    if (argc >= 2)
    {
        loop_count = atoi(argv[1]);
    }
    if (argc >= 3)
    {
        num_threads = atoi(argv[2]);
    }
    if (argc >= 4)
    {
        powersave = atoi(argv[3]);
    }
    if (argc >= 5)
    {
        gpu_device = atoi(argv[4]);
    }
    if (argc >= 6)
    {
        cooling_down = atoi(argv[5]);
    }

#if NCNN_CUDA
    if (loop_count <= 0 || gpu_device < -1 || (gpu_device == -1 && argc > 6))
    {
        show_usage();
        return -1;
    }

    bool use_cuda = gpu_device >= 0;
    bool bf16 = false;
    for (int i = 6; i < argc; i++)
    {
        if (strcmp(argv[i], "bf16=1") == 0)
            bf16 = true;
        else if (strcmp(argv[i], "bf16=0") == 0)
            bf16 = false;
        else if (strcmp(argv[i], "backend=vulkan") == 0 && NCNN_VULKAN)
            use_cuda = false;
        else
        {
            show_usage();
            return -1;
        }
    }
    if (bf16 && !use_cuda)
    {
        fprintf(stderr, "bf16=1 requires a CUDA device\n");
        return -1;
    }
    if (use_cuda)
        g_warmup_loop_count = 10;
    const bool use_vulkan_compute = gpu_device >= 0 && !use_cuda;
#else
    const bool use_vulkan_compute = gpu_device != -1;
#endif // NCNN_CUDA

    g_enable_cooling_down = cooling_down != 0;
    g_loop_count = loop_count;

    g_blob_pool_allocator.set_size_compare_ratio(0.f);
    g_workspace_pool_allocator.set_size_compare_ratio(0.f);

#if NCNN_VULKAN
    if (use_vulkan_compute)
    {
        g_warmup_loop_count = 10;

        g_vkdev = ncnn::get_gpu_device(gpu_device);

        g_blob_vkallocator = new ncnn::VkBlobAllocator(g_vkdev);
        g_staging_vkallocator = new ncnn::VkStagingAllocator(g_vkdev);
    }
#endif // NCNN_VULKAN

    ncnn::set_cpu_powersave(powersave);

    ncnn::set_omp_dynamic(0);
    ncnn::set_omp_num_threads(num_threads);

    ncnn::Option opt;
    opt.lightmode = true;
    opt.num_threads = num_threads;
    opt.blob_allocator = &g_blob_pool_allocator;
    opt.workspace_allocator = &g_workspace_pool_allocator;
#if NCNN_VULKAN
    opt.blob_vkallocator = g_blob_vkallocator;
    opt.workspace_vkallocator = g_blob_vkallocator;
    opt.staging_vkallocator = g_staging_vkallocator;
#endif // NCNN_VULKAN
    opt.use_winograd_convolution = true;
    opt.use_sgemm_convolution = true;
    opt.use_int8_inference = true;
    opt.use_vulkan_compute = use_vulkan_compute;
    opt.use_bf16_packed = true;
    opt.use_bf16_storage = true;
    opt.use_fp16_packed = false;
    opt.use_fp16_storage = false;
    opt.use_fp16_arithmetic = false;
    opt.use_int8_storage = true;
    opt.use_int8_arithmetic = true;
    opt.use_packing_layout = true;
#if NCNN_CUDA
    if (use_cuda && init_cuda(gpu_device, bf16, opt) != 0)
        return -1;
#endif // NCNN_CUDA

    fprintf(stderr, "loop_count = %d\n", g_loop_count);
    fprintf(stderr, "num_threads = %d\n", num_threads);
    fprintf(stderr, "powersave = %d\n", ncnn::get_cpu_powersave());
    fprintf(stderr, "gpu_device = %d\n", gpu_device);
    fprintf(stderr, "cooling_down = %d\n", (int)g_enable_cooling_down);
    fprintf(stderr, "%30s  %12s  %12s\n", "model", "prefill tps", "decode tps");

    const ModelConfig models[] = {
        {"hunyuan_0.5b", hunyuan_0_5b_instruct_decoder_ncnn_param_data, hunyuan_0_5b_instruct_proj_out_ncnn_param_data, 1024, 64},
        {"minicpm4_0.5b", minicpm4_0_5b_decoder_ncnn_param_data, minicpm4_0_5b_proj_out_ncnn_param_data, 1024, 32},
        {"qwen2.5_0.5b", qwen2_5_0_5b_decoder_ncnn_param_data, qwen2_5_0_5b_proj_out_ncnn_param_data, 896, 32},
        {"qwen3_0.6b", qwen3_0_6b_decoder_ncnn_param_data, qwen3_0_6b_proj_out_ncnn_param_data, 1024, 64},
        {"llama3.2_1b", llama3_2_1b_decoder_ncnn_param_data, llama3_2_1b_proj_out_ncnn_param_data, 2048, 32},
        {"tinyllama_1.1b", tinyllama_1_1b_decoder_ncnn_param_data, tinyllama_1_1b_proj_out_ncnn_param_data, 2048, 32},
        {"youtu_llm_2b", youtu_llm_2b_decoder_ncnn_param_data, youtu_llm_2b_proj_out_ncnn_param_data, 2048, 64},
    };

    const WeightConfig weights[] = {
        {0, ""},
#if NCNN_WEIGHT_QUANT
        {900, "_q8_0"},
        {904, "_q4_k"},
#endif // NCNN_WEIGHT_QUANT
    };

    for (size_t i = 0; i < sizeof(models) / sizeof(models[0]); i++)
    {
        for (size_t j = 0; j < sizeof(weights) / sizeof(weights[0]); j++)
        {
#if NCNN_CUDA
            // CUDA Gemm supports Q8_0 but not the GGUF Q4_K layout.
            if (opt.use_cuda && weights[j].quantize_term == 904)
                continue;
#endif // NCNN_CUDA
            int ret = benchmark_model(models[i], weights[j], opt);
            if (ret != 0)
            {
                fprintf(stderr, "benchmark %s%s failed %d\n", models[i].name, weights[j].suffix, ret);
                return ret;
            }
        }
    }

#if NCNN_VULKAN
    delete g_blob_vkallocator;
    delete g_staging_vkallocator;
#endif // NCNN_VULKAN

    return 0;
}
