// Copyright 2025 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "testutil.h"

#if NCNN_CUDA
#include "command.h"
#include "datareader.h"
#include "net.h"

#include <atomic>
#include <memory>
#include <thread>
#endif

static int test_sdpa(const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v, int mask_type, float scale = 0.f, int flag = 0)
{
    const int src_seqlen = q.h;
    const int dst_seqlen = k.h;

    ncnn::ParamDict pd;
    pd.set(5, mask_type != 0);
    pd.set(6, scale);

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(3);
    as[0] = q;
    as[1] = k;
    as[2] = v;

    if (mask_type)
    {
        ncnn::Mat mask;
        if (mask_type == 2)
            mask = RandomMat(dst_seqlen, src_seqlen, 1);
        else if (mask_type == 3)
            mask = RandomMat(dst_seqlen, src_seqlen, q.c);
        else
            mask = RandomMat(dst_seqlen, src_seqlen);

        if (mask_type == 4)
        {
            const int masked_seqlen = dst_seqlen / 2;
            for (int i = 0; i < src_seqlen; i++)
            {
                float* mptr = mask.row(i);
                for (int j = 0; j < masked_seqlen; j++)
                    mptr[j] = -10000.f;
            }
        }

        as.push_back(mask);
    }

    float epsilon = 0.001;

    int ret = test_layer("SDPA", pd, weights, as, 1, epsilon, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d) mask_type=%d scale=%f\n", q.w, q.h, q.c, k.w, k.h, k.c, v.w, v.h, v.c, mask_type, scale);
    }

    return ret;
}

#if NCNN_CUDA
static int compare_cuda_output_storage(const ncnn::Mat& reference, const std::vector<float>& storage, const ncnn::CudaMat& result)
{
    if (reference.dims != result.dims || reference.w != result.w || reference.h != result.h
            || reference.d != result.d || reference.c != result.c)
        return -1;

    for (int q = 0; q < result.c; q++)
    {
        for (int i = 0; i < result.w * result.h * result.d; i++)
        {
            const float expected = ((const float*)reference.data)[(size_t)q * reference.cstep + i];
            const float actual = storage[(size_t)q * result.cstep + i];
            if (!NearlyEqual(expected, actual, 0.001f))
            {
                fprintf(stderr, "CUDA storage mismatch c=%d i=%d expected=%f actual=%f\n", q, i, expected, actual);
                return -1;
            }
        }
    }

    return 0;
}
#endif

static int test_sdpa_kvcache(const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v, const ncnn::Mat& past_k, const ncnn::Mat& past_v, int attn_mask, float scale = 0.f)
{
    ncnn::ParamDict pd;
    pd.set(5, attn_mask);
    pd.set(6, scale);
    pd.set(7, 1);

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(5);
    as[0] = q;
    as[1] = k;
    as[2] = v;
    as[3] = past_k;
    as[4] = past_v;
    if (attn_mask)
    {
        ncnn::Mat mask(k.h + past_k.h, q.h, q.c);
        Randomize(mask);
        as.insert(as.begin() + 3, mask);
    }

#if NCNN_CUDA
    const int typeindex = ncnn::layer_to_index("SDPA");
    std::vector<ncnn::Mat> reference_inputs(as.size());
    for (size_t i = 0; i < as.size(); i++)
        reference_inputs[i] = as[i].clone();

    std::vector<ncnn::Mat> reference(3);
    ncnn::Layer* reference_op = ncnn::create_layer_naive(typeindex);
    if (!reference_op)
        return -1;
    int ret = reference_op->load_param(pd);
    if (ret == 0)
    {
        ncnn::ModelBinFromMatArray model(weights.data());
        ret = reference_op->load_model(model);
    }
    if (ret == 0)
        ret = reference_op->forward(reference_inputs, reference, ncnn::Option());
    delete reference_op;

    if (ret == 0)
    {
        ncnn::Layer* cuda_op = ncnn::create_layer_cuda(typeindex);
        if (!cuda_op)
            return -1;
        ret = cuda_op->load_param(pd);
        if (ret == 0)
        {
            ncnn::ModelBinFromMatArray model(weights.data());
            ret = cuda_op->load_model(model);
        }

        ncnn::Option opt;
        opt.use_cuda = true;
        opt.use_packing_layout = false;
        std::vector<std::vector<float> > cuda_output_storage;
        std::vector<ncnn::CudaMat> cuda_inputs(as.size());
        std::vector<ncnn::CudaMat> cuda_results(3);
        for (size_t i = 0; ret == 0 && i < as.size(); i++)
        {
            if (as[i].empty())
                continue;
            cuda_inputs[i].create_like(as[i]);
            if (cuda_inputs[i].empty()
                    || ncnn::cudaMemcpy(cuda_inputs[i].gpu_data, as[i].data, cuda_inputs[i].total() * cuda_inputs[i].elemsize,
                                        ncnn::cudaMemcpyHostToDevice) != ncnn::cudaSuccess)
                ret = -1;
        }
        if (ret == 0)
            ret = cuda_op->forward(cuda_inputs, cuda_results, opt);
        if (ret == 0)
        {
            cuda_output_storage.resize(cuda_results.size());
            for (size_t i = 0; i < cuda_results.size(); i++)
            {
                const ncnn::CudaMat& result = cuda_results[i];
                if (result.dims != 3)
                {
                    ret = -1;
                    break;
                }
                cuda_output_storage[i].resize(result.total());
                if (ret == 0)
                    ret = ncnn::cudaMemcpy(cuda_output_storage[i].data(), result.gpu_data, result.total() * 4u,
                                           ncnn::cudaMemcpyDeviceToHost);
                if (ret != 0)
                    break;
            }
            for (size_t i = 0; ret == 0 && i < cuda_results.size(); i++)
                ret = compare_cuda_output_storage(reference[i], cuda_output_storage[i], cuda_results[i]);
        }
        delete cuda_op;
    }
#else
    int ret = 0;
#endif

    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa_kvcache failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d) past=%d mask=%d scale=%f\n",
                q.w, q.h, q.c, k.w, k.h, k.c, v.w, v.h, v.c, past_k.h, attn_mask, scale);
    }

    return ret;
}

static int test_sdpa_0()
{
    return 0
           || test_sdpa(RandomMat(16, 3, 4), RandomMat(16, 1, 2), RandomMat(24, 1, 2), 0)
           || test_sdpa(RandomMat(24, 5, 4), RandomMat(24, 7, 2), RandomMat(16, 7, 2), 3)
           || test_sdpa(RandomMat(32, 17, 4), RandomMat(32, 9, 2), RandomMat(40, 9, 2), 1, -0.4f)
           || test_sdpa(RandomMat(16, 3, 2), RandomMat(16, 17, 1), RandomMat(24, 17, 1), 4)
           || test_sdpa(RandomMat(64, 1, 16), RandomMat(64, 521, 1), RandomMat(48, 521, 1), 0)
           || test_sdpa(RandomMat(63, 1, 31), RandomMat(63, 37, 1), RandomMat(47, 37, 1), 3, 0.f, TEST_LAYER_ENABLE_THREADING)
           || test_sdpa(RandomMat(65, 1, 4), RandomMat(65, 37, 4), RandomMat(33, 37, 4), 1)
           || test_sdpa(RandomMat(80, 1, 8), RandomMat(80, 521, 2), RandomMat(96, 521, 2), 1, -0.4f)
           || test_sdpa(RandomMat(63, 31, 15), RandomMat(63, 31, 3), RandomMat(47, 31, 3), 2, 0.2f)
           || test_sdpa(RandomMat(27, 5, 15), RandomMat(27, 37, 3), RandomMat(23, 37, 3), 3, 0.f, TEST_LAYER_ENABLE_THREADING)
           || test_sdpa(RandomMat(128, 17, 4), RandomMat(128, 127, 4), RandomMat(192, 127, 4), 4)
           || test_sdpa(RandomMat(32, 66, 8), RandomMat(32, 66, 8), RandomMat(20, 66, 8), 0)
           || test_sdpa(RandomMat(26, 64, 8), RandomMat(26, 61, 8), RandomMat(18, 61, 8), 1)
           || test_sdpa(RandomMat(64, 128, 12), RandomMat(64, 128, 2), RandomMat(64, 128, 2), 0)
           || test_sdpa(RandomMat(28, 17, 15), RandomMat(28, 32, 5), RandomMat(11, 32, 5), 1, -0.4f)
           || test_sdpa(RandomMat(128, 56, 56), RandomMat(128, 56, 56), RandomMat(128, 56, 56), 0)
           || test_sdpa(RandomMat(128, 128, 56), RandomMat(128, 128, 56), RandomMat(128, 128, 56), 0)
           || test_sdpa(RandomMat(128, 17, 32), RandomMat(128, 37, 8), RandomMat(80, 37, 8), 3, 0.125f)
           || test_sdpa(RandomMat(64, 1, 16), RandomMat(64, 257, 4), RandomMat(48, 257, 4), 1, -0.25f)
           || test_sdpa_kvcache(RandomMat(128, 5, 16), RandomMat(128, 7, 4), RandomMat(96, 7, 4),
                               RandomMat(128, 23, 4), RandomMat(96, 23, 4), 0, 0.2f)
           || test_sdpa_kvcache(RandomMat(48, 3, 12), RandomMat(48, 2, 3), RandomMat(40, 2, 3),
                               RandomMat(48, 19, 3), RandomMat(40, 19, 3), 1, 0.f)
           || test_sdpa_kvcache(RandomMat(64, 2, 8), RandomMat(64, 3, 2), RandomMat(64, 3, 2),
                               ncnn::Mat(), ncnn::Mat(), 0, 0.f);
}

#if NCNN_INT8
static int test_sdpa_int8(const ncnn::Mat& q, const ncnn::Mat& k, const ncnn::Mat& v, int attn_mask, float scale = 0.f)
{
    const int src_seqlen = q.h;
    const int dst_seqlen = k.h;

    ncnn::ParamDict pd;
    pd.set(5, attn_mask);
    pd.set(6, scale);
    pd.set(18, 2); // int8_scale_term

    std::vector<ncnn::Mat> weights(0);

    std::vector<ncnn::Mat> as(3);
    as[0] = q;
    as[1] = k;
    as[2] = v;

    if (attn_mask)
    {
        as.push_back(RandomMat(dst_seqlen, src_seqlen));
    }

    float epsilon = 0.01;

    int flag = 0;
#if NCNN_CUDA
    flag |= TEST_LAYER_DISABLE_CUDA_TESTING;
#endif
    int ret = test_layer("SDPA", pd, weights, as, 1, epsilon, flag);
    if (ret != 0)
    {
        fprintf(stderr, "test_sdpa_int8 failed q=(%d %d %d) k=(%d %d %d) v=(%d %d %d) attn_mask=%d scale=%f\n", q.w, q.h, q.c, k.w, k.h, k.c, v.w, v.h, v.c, attn_mask, scale);
    }

    return ret;
}

static int test_sdpa_1()
{
    return 0
           || test_sdpa_int8(RandomMat(32, 66, 8), RandomMat(32, 66, 8), RandomMat(20, 66, 8), 0)
           || test_sdpa_int8(RandomMat(26, 64, 8), RandomMat(26, 61, 8), RandomMat(18, 61, 8), 1)
           || test_sdpa_int8(RandomMat(40, 62, 7), RandomMat(40, 61, 7), RandomMat(24, 61, 7), 0)
           || test_sdpa_int8(RandomMat(24, 22, 6), RandomMat(24, 19, 6), RandomMat(16, 19, 6), 1)
           || test_sdpa_int8(RandomMat(64, 128, 12), RandomMat(64, 128, 2), RandomMat(64, 128, 2), 0)
           || test_sdpa_int8(RandomMat(48, 122, 12), RandomMat(64, 127, 2), RandomMat(64, 127, 2), 1)
           || test_sdpa_int8(RandomMat(44, 128, 4), RandomMat(44, 123, 4), RandomMat(55, 123, 4), 0, 1.f)
           || test_sdpa_int8(RandomMat(12, 127, 4), RandomMat(12, 127, 4), RandomMat(55, 127, 4), 1, 1.f)
           || test_sdpa_int8(RandomMat(28, 17, 15), RandomMat(28, 127, 5), RandomMat(32, 127, 5), 0, 0.1f)
           || test_sdpa_int8(RandomMat(28, 17, 15), RandomMat(28, 32, 5), RandomMat(11, 32, 5), 1, -0.4f);
}
#endif

#if NCNN_CUDA
static int compare_sdpa_cuda(const ncnn::Mat& expected, const ncnn::CudaMat& actual)
{
    if (!actual.gpu_data)
        return -1;

    std::vector<float> storage(actual.total());
    if (ncnn::cudaMemcpy(storage.data(), actual.gpu_data, storage.size() * sizeof(float),
                         ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess)
        return -1;

    return compare_cuda_output_storage(expected, storage, actual);
}

static int test_sdpa_cuda_shared_layer()
{
    const int type = ncnn::layer_to_index("SDPA");
    ncnn::ParamDict pd;
    std::unique_ptr<ncnn::Layer> layer(ncnn::create_layer_cuda(type));
    if (!layer || layer->load_param(pd))
        return -1;

    const std::vector<ncnn::Mat> inputs[] = {
        {RandomMat(64, 64, 4), RandomMat(64, 72, 2), RandomMat(64, 72, 2)},
        {RandomMat(64, 96, 4), RandomMat(64, 128, 2), RandomMat(64, 128, 2)}
    };
    std::vector<ncnn::Mat> expected[] = {std::vector<ncnn::Mat>(1), std::vector<ncnn::Mat>(1)};
    for (int i = 0; i < 2; i++)
        if (test_layer_naive(type, pd, {}, inputs[i], 1, expected[i], 0))
            return -1;

    std::atomic<int> ready(0);
    int errors[2] = {0, 0};
    auto run = [&](int i) {
        ncnn::Option opt;
        opt.use_cuda = true;
        std::vector<ncnn::CudaMat> input(3), output(1);
        for (int j = 0; j < 3; j++)
            input[j] = ncnn::CudaMat(inputs[i][j]);

        ready.fetch_add(1);
        while (ready.load() != 2)
            std::this_thread::yield();

        for (int n = 0; n < 12; n++)
        {
            if (layer->forward(input, output, opt) || compare_sdpa_cuda(expected[i][0], output[0]))
            {
                errors[i] = -1;
                break;
            }
        }
    };
    std::thread first(run, 0);
    std::thread second(run, 1);
    first.join();
    second.join();
    if (errors[0] || errors[1])
        fprintf(stderr, "test_sdpa_cuda_shared_layer failed\n");
    return errors[0] || errors[1];
}

static int test_sdpa_cuda_budget()
{
    // The aligned cuBLAS score matrix would exceed 64 MiB.
    const int type = ncnn::layer_to_index("SDPA");
    ncnn::ParamDict pd;
    const std::vector<ncnn::Mat> inputs = {
        RandomMat(64, 1024, 16), RandomMat(64, 1025, 1), RandomMat(64, 1025, 1)
    };
    std::unique_ptr<ncnn::Layer> layer(ncnn::create_layer_cuda(type));
    std::vector<ncnn::CudaMat> input(3), output(1);
    for (int i = 0; i < 3; i++)
        input[i] = ncnn::CudaMat(inputs[i]);
    ncnn::Option opt;
    opt.use_cuda = true;
    if (!layer || layer->load_param(pd) || layer->forward(input, output, opt) || !output[0].gpu_data)
        return -1;

    // Check the first and last heads against the CPU without repeating all 16 heads.
    for (int head = 0; head < 16; head += 15)
    {
        std::vector<ncnn::Mat> reference_inputs = inputs;
        reference_inputs[0] = inputs[0].channel(head).reshape(64, 1024, 1);
        std::vector<ncnn::Mat> expected(1);
        if (test_layer_naive(type, pd, {}, reference_inputs, 1, expected, 0))
            return -1;

        ncnn::Mat actual(64, 1024, 1);
        const float* gpu_head = (const float*)output[0].gpu_data + head * output[0].cstep;
        if (ncnn::cudaMemcpy(actual.data, gpu_head, actual.total() * sizeof(float),
                             ncnn::cudaMemcpyDeviceToHost) != ncnn::cudaSuccess || CompareMat(expected[0], actual))
        {
            fprintf(stderr, "test_sdpa_cuda_budget failed head=%d\n", head);
            return -1;
        }
    }
    return 0;
}

#if NCNN_STRING
static int test_sdpa_cuda_net_cache()
{
    static const char param[] =
        "7767517\n"
        "7 9\n"
        "Input input_q 0 1 q\n"
        "Input input_k 0 1 k\n"
        "Input input_v 0 1 v\n"
        "Input input_mask 0 1 mask\n"
        "Input input_past_k 0 1 past_k\n"
        "Input input_past_v 0 1 past_v\n"
        "SDPA sdpa 6 3 q k v mask past_k past_v out key_cache value_cache 5=2 7=1\n";

    ncnn::CudaAllocator cache_allocator;
    if (cache_allocator.create(0))
        return -1;

    ncnn::Net net;
    net.opt.use_cuda = true;
    net.opt.use_packing_layout = false;
    ncnn::DataReader model;
    if (net.load_param_mem(param) || net.load_model(model))
        return -1;

    const int type = ncnn::layer_to_index("SDPA");
    ncnn::ParamDict pd;
    pd.set(5, 1);
    pd.set(7, 1);
    std::unique_ptr<ncnn::Layer> reference(ncnn::create_layer_naive(type));
    if (!reference || reference->load_param(pd))
        return -1;

    ncnn::Option cpu_opt;
    cpu_opt.num_threads = 1;
    ncnn::CudaCompute cuda(0);
    ncnn::CudaMat key_cache, value_cache;
    std::vector<ncnn::Mat> inputs(6);
    std::vector<ncnn::Mat> expected(3);
    for (int step = 0; step <= 17; step++)
    {
        const bool short_mask = step == 17;
        inputs[0] = RandomMat(16, 1, 4);
        inputs[1] = RandomMat(16, 1, 2);
        inputs[2] = RandomMat(24, 1, 2);
        inputs[3] = RandomMat(short_mask ? 1 : step + 1, (int)1);
        ncnn::Extractor ex = net.create_extractor();
        ex.set_kvcache_cudaallocator(&cache_allocator);
        if (ex.input("q", inputs[0]) || ex.input("k", inputs[1]) || ex.input("v", inputs[2]) ||
                ex.input("mask", inputs[3]))
            return -1;
        if (step > 0 && (ex.input("past_k", key_cache) || ex.input("past_v", value_cache)))
            return -1;

        ncnn::CudaMat output;
        if (short_mask)
        {
            if (ex.extract("out", output, cuda) == 0)
            {
                fprintf(stderr, "test_sdpa_cuda_net_cache accepted a short mask\n");
                return -1;
            }
            break;
        }

        const void* old_key = key_cache.gpu_data;
        const size_t old_capacity = key_cache.empty() ? 0 : key_cache.cstep / key_cache.w;
        ncnn::Mat host_cache;
        if (reference->forward(inputs, expected, cpu_opt) || ex.extract("out", output, cuda) ||
                ex.extract("key_cache", key_cache, cuda) || ex.extract("value_cache", value_cache, cuda) ||
                ex.extract("value_cache", host_cache) ||
                key_cache.allocator != &cache_allocator || value_cache.allocator != &cache_allocator ||
                (old_key && (key_cache.gpu_data == old_key) != ((size_t)(step + 1) <= old_capacity)) ||
                compare_sdpa_cuda(expected[0], output) || compare_sdpa_cuda(expected[1], key_cache) ||
                compare_sdpa_cuda(expected[2], value_cache) || CompareMat(expected[2], host_cache))
        {
            fprintf(stderr, "test_sdpa_cuda_net_cache failed step=%d\n", step);
            return -1;
        }
        inputs[4] = expected[1];
        inputs[5] = expected[2];
    }

    return 0;
}
#endif
#endif

int main()
{
    SRAND(7767517);

    return test_sdpa_0()
#if NCNN_INT8
           || test_sdpa_1()
#endif
#if NCNN_CUDA
           || test_sdpa_cuda_shared_layer()
           || test_sdpa_cuda_budget()
#if NCNN_STRING
           || test_sdpa_cuda_net_cache()
#endif
           || test_sdpa(RandomMat(64, 1, 8), RandomMat(64, 515, 2), RandomMat(96, 515, 2), 3, -0.125f)
#endif
           ;
}
