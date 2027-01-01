// Copyright 2017 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "net.h"

#include "command.h"
#include "cpu.h"
#include "datareader.h"
#include "layer_type.h"
#include "modelbin.h"
#include "paramdict.h"

#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <string.h>

#if NCNN_CUDA
#include "gpu.h"
#include <algorithm>
#include <memory>
#include <utility>
#endif

#if NCNN_BENCHMARK
#include "benchmark.h"
#endif // NCNN_BENCHMARK

#if NCNN_VULKAN
#include "command.h"
#include "pipelinecache.h"
#endif // NCNN_VULKAN

namespace ncnn {

#if NCNN_VALIDATION
// bound model header allocations, including repeated blob references
static const int max_net_count = 1000000;
#endif // NCNN_VALIDATION

class NetPrivate
{
public:
    NetPrivate(Option& _opt);

    Option& opt;

    friend class Extractor;
    int forward_layer(int layer_index, std::vector<Mat>& blob_mats, const Option& opt) const;

#if NCNN_CUDA
    int forward_layer(int layer_index, std::vector<Mat>& blob_mats, std::vector<CudaMat>& blob_mats_cuda, CudaCompute& cmd, const Option& opt) const;
#endif

#if NCNN_VULKAN
    int forward_layer(int layer_index, std::vector<Mat>& blob_mats, std::vector<VkMat>& blob_mats_gpu, VkCompute& cmd, const Option& opt) const;
#endif // NCNN_VULKAN

    int convert_layout(Mat& bottom_blob, const Layer* layer, const Option& opt) const;
#if NCNN_VULKAN
    int convert_layout(VkMat& bottom_blob, const Layer* layer, VkCompute& cmd, const Option& opt) const;
#endif // NCNN_VULKAN

    int do_forward_layer(const Layer* layer, std::vector<Mat>& blob_mats, const Option& opt) const;
#if NCNN_CUDA
    int do_forward_layer(const Layer* layer, std::vector<CudaMat>& blob_mats_cuda, CudaCompute& cmd, const Option& opt) const;
#endif
#if NCNN_VULKAN
    int do_forward_layer(const Layer* layer, std::vector<VkMat>& blob_mats_gpu, VkCompute& cmd, const Option& opt) const;
#endif // NCNN_VULKAN

#if NCNN_CUDA
    int run_cuda_batch(CudaBatchCache& cache, const std::vector<int>& group, int result, std::vector<Mat>& host, std::vector<CudaMat>& device, CudaCompute& cmd, const Option& opt) const;
    int forward_cuda_batches(int layer_index, int result, std::vector<Mat>& host, std::vector<CudaMat>& device, CudaCompute& cmd, const Option& opt) const;
    int prepare_cuda_blob(const Mat& host, CudaMat& blob, CudaCompute& cmd, const Option& opt) const;
    int extract_cuda(ExtractorPrivate* d, int blob_index, CudaMat* feat, CudaCompute& cmd) const;
#endif // NCNN_CUDA

    int find_overwrite_builtin_layer_index(int typeindex) const;
    // release layers, blobs and graph indexes before pipeline creation or after pipeline destruction
    void clear_layers();
    void destroy_layer(Layer* layer);
    int load_shape_hints(Layer* layer, const ParamDict& pd);
#if NCNN_VALIDATION
    int check_graph_cycles() const;
#endif // NCNN_VALIDATION

    void update_input_output_indexes();
#if NCNN_STRING
    void update_input_output_names();
#endif // NCNN_STRING

    std::vector<Blob> blobs;
    std::vector<Layer*> layers;

    std::vector<int> input_blob_indexes;
    std::vector<int> output_blob_indexes;
#if NCNN_STRING
    std::vector<const char*> input_blob_names;
    std::vector<const char*> output_blob_names;
#endif // NCNN_STRING

    std::vector<custom_layer_registry_entry> custom_layer_registry;
    std::vector<overwrite_builtin_layer_registry_entry> overwrite_builtin_layer_registry;

    PoolAllocator* local_blob_allocator;
    PoolAllocator* local_workspace_allocator;

#if defined _WIN32 || __ANDROID__ || defined __OHOS__ || defined __linux__ || __APPLE__
    MappedFile mapped_model_file;
#endif

#if NCNN_CUDA
    const CudaDevice* cudadev;
    std::vector<const CudaDevice*> cuda_extra_devices;
    std::shared_ptr<CudaBatchCache> cuda_batches;
#endif

#if NCNN_VULKAN
    const VulkanDevice* vkdev;

    std::string weight_file_directory;
    VkWeightAllocator* weight_vkallocator;
    VkAllocator* weight_staging_vkallocator;

    PipelineCache* pipeline_cache;
#endif // NCNN_VULKAN
};

NetPrivate::NetPrivate(Option& _opt)
    : opt(_opt)
{
    local_blob_allocator = 0;
    local_workspace_allocator = 0;

#if NCNN_CUDA
    cudadev = 0;
#endif

#if NCNN_VULKAN
    vkdev = 0;
    weight_vkallocator = 0;
    weight_staging_vkallocator = 0;
    pipeline_cache = 0;
#endif // NCNN_VULKAN
}

static Option get_masked_option(const Option& opt, const Layer* layer)
{
    // mask option usage as layer specific featmask
    const int featmask = layer->featmask;

    Option opt1 = opt;
    opt1.use_fp16_arithmetic = opt1.use_fp16_arithmetic && !(featmask & (1 << 0));
    opt1.use_fp16_packed = opt1.use_fp16_packed && !(featmask & (1 << 1));
    opt1.use_fp16_storage = opt1.use_fp16_storage && !(featmask & (1 << 1));
    opt1.use_bf16_packed = opt1.use_bf16_packed && !(featmask & (1 << 2));
    opt1.use_bf16_storage = opt1.use_bf16_storage && !(featmask & (1 << 2));
    opt1.use_int8_packed = opt1.use_int8_packed && !(featmask & (1 << 3));
    opt1.use_int8_storage = opt1.use_int8_storage && !(featmask & (1 << 3));
    opt1.use_int8_arithmetic = opt1.use_int8_arithmetic && !(featmask & (1 << 3));
    opt1.use_vulkan_compute = opt1.use_vulkan_compute && !(featmask & (1 << 4));
    opt1.use_tensor_storage = opt1.use_tensor_storage && !(featmask & (1 << 4));
    opt1.use_sgemm_convolution = opt1.use_sgemm_convolution && !(featmask & (1 << 5));
    opt1.use_winograd_convolution = opt1.use_winograd_convolution && !(featmask & (1 << 6));

    if (featmask & (1 << 7))
        opt1.num_threads = 1;

#if NCNN_BF16
    if (!layer->support_vulkan || !opt1.use_vulkan_compute)
    {
        // fp16 and bf16 blobs are indistinguishable, all cpu layers in a network share one 16bit storage type
        // fp16 takes the priority when the cpu stores fp16 blobs, featmask never switches a layer to the other one
        bool use_fp16_storage = false;
#if (__ARM_FEATURE_MVE & 2)
        use_fp16_storage = opt.use_fp16_storage;
#endif
#if NCNN_ARM82
        use_fp16_storage = use_fp16_storage || (opt.use_fp16_storage && cpu_support_arm_asimdhp());
#endif
#if NCNN_VFPV4
        use_fp16_storage = use_fp16_storage || (opt.use_fp16_storage && !opt.use_bf16_storage && cpu_support_arm_vfpv4());
#endif
#if NCNN_ZFH
        use_fp16_storage = use_fp16_storage || (opt.use_fp16_storage && (cpu_support_riscv_zvfh() || (!cpu_support_riscv_v() && cpu_support_riscv_zfh())));
#endif
        if (use_fp16_storage)
            opt1.use_bf16_storage = false;
        else if (opt.use_bf16_storage)
            opt1.use_fp16_storage = false;
    }
#endif // NCNN_BF16

    return opt1;
}

int NetPrivate::forward_layer(int layer_index, std::vector<Mat>& blob_mats, const Option& opt) const
{
    if (layer_index < 0 || layer_index >= (int)layers.size() || !layers[layer_index])
    {
        NCNN_LOGE("invalid layer index %d", layer_index);
        return -1;
    }

    const Layer* layer = layers[layer_index];

    if (layer->typeindex == LayerType::Input)
        return 0;

    //NCNN_LOGE("forward_layer %d %s", layer_index, layer->name.c_str());

    // load bottom blobs
    for (size_t i = 0; i < layer->bottoms.size(); i++)
    {
        int bottom_blob_index = layer->bottoms[i];

        if (blob_mats[bottom_blob_index].dims == 0)
        {
            int ret = forward_layer(blobs[bottom_blob_index].producer, blob_mats, opt);
            if (ret != 0)
                return ret;
        }
    }

#if NCNN_BENCHMARK
    double start = get_current_time();
    Mat bottom_blob;
    if (layer->one_blob_only)
    {
        int bottom_blob_index = layer->bottoms[0];
        bottom_blob.dims = blob_mats[bottom_blob_index].dims;
        bottom_blob.w = blob_mats[bottom_blob_index].w;
        bottom_blob.h = blob_mats[bottom_blob_index].h;
        bottom_blob.d = blob_mats[bottom_blob_index].d;
        bottom_blob.c = blob_mats[bottom_blob_index].c;
        bottom_blob.elempack = blob_mats[bottom_blob_index].elempack;
        bottom_blob.elemsize = blob_mats[bottom_blob_index].elemsize;
    }
#endif
    int ret = do_forward_layer(layer, blob_mats, get_masked_option(opt, layer));
#if NCNN_BENCHMARK
    double end = get_current_time();
    if (layer->one_blob_only)
    {
        int top_blob_index = layer->tops[0];
        benchmark(layer, bottom_blob, blob_mats[top_blob_index], start, end);
    }
    else
    {
        benchmark(layer, start, end);
    }
#endif
    if (ret != 0)
        return ret;

    //     NCNN_LOGE("forward_layer %d %s done", layer_index, layer->name.c_str());
    //     const Mat& blob = blob_mats[layer->tops[0]];
    //     NCNN_LOGE("[%-2d %-16s %-16s]  %d    blobs count = %-3d   size = %-3d x %-3d", layer_index, layer->type.c_str(), layer->name.c_str(), layer->tops[0], blob.c, blob.h, blob.w);

    return 0;
}

#if NCNN_CUDA
int NetPrivate::prepare_cuda_blob(const Mat& host, CudaMat& blob, CudaCompute& cmd, const Option& opt) const
{
    if (blob.dims == 0)
    {
        if (host.dims == 0)
            return 0;

        cmd.record_upload(host, blob, opt);
        if (blob.empty())
            return -100;

        return 0;
    }

    // 分配器匹配时免去复制，实际访问的流依赖由前向提交或缓存提取处理。
    if (blob.allocator == opt.blob_cudaallocator || (blob.allocator && blob.allocator == opt.kvcache_cudaallocator))
        return 0;

    // 网络限定可用的对端设备，命令负责跨流依赖和复制
    const CudaDevice* owner = blob.allocator ? blob.allocator->cudadev : 0;
    if (owner && owner->info.device_index() != opt.cuda_device_index
        && (!opt.use_p2p || std::find(cuda_extra_devices.begin(), cuda_extra_devices.end(), owner) == cuda_extra_devices.end()))
    {
        NCNN_LOGE("CUDA device %d cannot access input on device %d", opt.cuda_device_index, owner->info.device_index());
        return -1;
    }

    CudaMat local;
    cmd.record_clone(blob, local, opt);
    if (local.empty())
        return -100;

    blob = local;
    return 0;
}

static Option cuda_upload_option(const Option& opt, const Layer* layer)
{
    // Explicit casts and INT32 indices/accumulators require an unmodified upload.
    Option opt_upload = layer->featmask ? get_masked_option(opt, layer) : opt;
    const bool convert = layer->typeindex != LayerType::Cast && layer->typeindex != LayerType::Embed && layer->typeindex != LayerType::Dequantize;
    opt_upload.use_bf16_storage = convert && opt_upload.use_bf16_storage && layer->support_bf16_storage;
    opt_upload.use_fp16_storage = convert && opt_upload.use_fp16_storage && !opt.use_bf16_storage && layer->support_fp16_storage;
    return opt_upload;
}

int NetPrivate::forward_layer(int layer_index, std::vector<Mat>& blob_mats, std::vector<CudaMat>& blob_mats_cuda, CudaCompute& cmd, const Option& opt) const
{
    if (layer_index < 0 || layer_index >= (int)layers.size() || !layers[layer_index])
    {
        NCNN_LOGE("invalid layer index %d", layer_index);
        return -1;
    }

    const Layer* layer = layers[layer_index];

    if (layer->typeindex == LayerType::Input)
        return 0;

    // 先完成所有上游分支的递归，避免其他分支读到尚未回写的 CPU 张量
    for (int bottom_blob_index : layer->bottoms)
    {
        if (blob_mats_cuda[bottom_blob_index].dims == 0 && blob_mats[bottom_blob_index].dims == 0)
        {
            int ret = forward_layer(blobs[bottom_blob_index].producer, blob_mats, blob_mats_cuda, cmd, opt);
            if (ret != 0)
                return ret;
        }
    }

    if (layer->support_cuda)
    {
        const Option opt_upload = cuda_upload_option(opt, layer);

        bool shared_input = false;
        for (int bottom_blob_index : layer->bottoms)
        {
            int ret = prepare_cuda_blob(blob_mats[bottom_blob_index], blob_mats_cuda[bottom_blob_index], cmd, opt_upload);
            if (ret != 0)
                return ret;

            // 其他线程可能正通过另一条命令借用本流的输入。共享时要等到归还
            // 事件已入队再提交本层，独占的流内中间结果则可以直接使用。
            const CudaMat& input = blob_mats_cuda[bottom_blob_index];
            if (input.refcount && NCNN_XADD(input.refcount, 0) > 1)
                shared_input = true;
            if (opt.lightmode)
                blob_mats[bottom_blob_index].release();
        }

        const auto forward = [&]() {
            if (layer->featmask)
                return do_forward_layer(layer, blob_mats_cuda, cmd, get_masked_option(opt, layer));
            return do_forward_layer(layer, blob_mats_cuda, cmd, opt);
        };

        int ret;
        CudaAllocator* stream_allocator = cmd.blob_allocator();
        if (!shared_input && opt.blob_cudaallocator == stream_allocator && opt.workspace_cudaallocator == stream_allocator && !opt.kvcache_cudaallocator)
        {
            ret = forward();
        }
        else
        {
            // 在原地判断及 lightmode 释放之前登记所有输入，覆盖 KV 原地追加和扩容。
            std::vector<const CudaMat*> inputs;
            inputs.reserve(layer->bottoms.size());
            for (int index : layer->bottoms)
                inputs.push_back(&blob_mats_cuda[index]);

            ret = cmd.submit(inputs.data(), inputs.size(), [&](cudaStream_t) { return forward(); });
        }
        if (ret != 0)
            return ret;

        for (int top_blob_index : layer->tops)
            blob_mats[top_blob_index].release();
        return 0;
    }

    // CPU 层按需下载所有输入，等待一次后再将结果放入缓存
    Option opt_download = opt;
    opt_download.use_packing_layout = layer->support_packing;
    const bool keep_storage = layer->typeindex == LayerType::Cast;
    const int download_bits = !keep_storage && (opt.use_bf16_storage || opt.use_fp16_storage) ? 32 : 16;
    std::vector<Mat> downloads;
    for (size_t i = 0; i < layer->bottoms.size(); i++)
    {
        const int index = layer->bottoms[i];
        CudaMat& src = blob_mats_cuda[index];
        if (src.dims == 0)
            continue;

        if (blob_mats[index].dims != 0 && (src.elemsize != 2u || blob_mats[index].elembits() == download_bits))
            continue;

        if (src.allocator && src.allocator->cudadev && src.allocator->cudadev->info.device_index() != opt.cuda_device_index)
        {
            int ret = prepare_cuda_blob(blob_mats[index], src, cmd, opt);
            if (ret != 0)
                return ret;
        }

        if (downloads.empty())
            downloads.resize(layer->bottoms.size());
        if (keep_storage)
            cmd.record_clone(src, downloads[i], opt);
        else
            cmd.record_download(src, downloads[i], opt_download);

        if (downloads[i].empty())
            return -100;
    }

    if (!downloads.empty())
    {
        // reset 会等待当前流并回写下载结果，后续层继续使用这条流
        int ret = cmd.reset();
        if (ret != 0)
            return ret;

        for (size_t i = 0; i < downloads.size(); i++)
        {
            if (downloads[i].empty())
                continue;

            const int index = layer->bottoms[i];
            blob_mats[index] = downloads[i];
        }
        downloads.clear();
    }

    if (opt.lightmode)
    {
        for (int index : layer->bottoms)
            blob_mats_cuda[index].release();
    }

    // CPU 输出留在主存，直到下游 CUDA 层或调用者需要时才上传
    int ret = do_forward_layer(layer, blob_mats, get_masked_option(opt, layer));
    if (ret != 0)
        return ret;

    for (int top_blob_index : layer->tops)
        blob_mats_cuda[top_blob_index].release();
    return 0;
}

// 图只绑定本流的私有地址。缓存键不包含调用者的输入指针，每帧在图外填充输入。
// 只记录可重放的一段 CUDA 层，CPU 层、动态读回和用户层按原有路径执行。
class CudaBatchPlan
{
public:
    struct Input
    {
        int index;
        const Layer* consumer;
        bool device;
        int dims, w, h, d, c;
        size_t elemsize, cstep;

        bool operator==(const Input& other) const
        {
            return index == other.index && consumer == other.consumer && device == other.device
                   && dims == other.dims && w == other.w && h == other.h && d == other.d && c == other.c
                   && elemsize == other.elemsize && cstep == other.cstep;
        }
    };

    bool matches(const std::vector<int>& group, const std::vector<Input>& sources, const Option& current) const
    {
        if (opt.blob_cudaallocator != current.blob_cudaallocator || order != group || layout != sources)
            return false;
        if (opt.lightmode != current.lightmode || opt.use_packing_layout != current.use_packing_layout
            || opt.use_fp16_storage != current.use_fp16_storage || opt.use_fp16_arithmetic != current.use_fp16_arithmetic
            || opt.use_fp16_packed != current.use_fp16_packed || opt.use_bf16_storage != current.use_bf16_storage
            || opt.use_bf16_packed != current.use_bf16_packed || opt.use_tf32_arithmetic != current.use_tf32_arithmetic
            || opt.use_int8_inference != current.use_int8_inference || opt.use_int8_storage != current.use_int8_storage
            || opt.use_int8_arithmetic != current.use_int8_arithmetic || opt.use_int8_packed != current.use_int8_packed
            || opt.use_cooperative_matrix != current.use_cooperative_matrix || opt.use_sgemm_convolution != current.use_sgemm_convolution
            || opt.use_winograd_convolution != current.use_winograd_convolution || opt.use_winograd23_convolution != current.use_winograd23_convolution
            || opt.use_winograd43_convolution != current.use_winograd43_convolution || opt.use_winograd63_convolution != current.use_winograd63_convolution
            || opt.kvcache_max_seqlen_hint != current.kvcache_max_seqlen_hint)
            return false;

        return true;
    }

    bool available() const
    {
        // 已返回的输出和 Extractor 中间缓存仍由调用者持有时，不能覆盖这块工作区。
        for (const auto& ref : owned)
            if (NCNN_XADD(ref.first, 0) != ref.second)
                return false;
        return true;
    }

    int stage(const std::vector<Mat>& host, const std::vector<CudaMat>& device, CudaCompute& cmd, const Option& current)
    {
        for (size_t i = 0; i < layout.size(); i++)
        {
            const Input& src = layout[i];
            CudaMat& dst = inputs[i];
            if (src.device)
            {
                if (dst.empty())
                {
                    // 试录只使用布局和稳定地址。元数据操作无需为试录复制设备数据。
                    dst.create_like(device[src.index], current.blob_cudaallocator);
                    if (dst.empty())
                        return -100;
                }
                continue;
            }

            const Option upload = cuda_upload_option(current, src.consumer);
            if (dst.empty())
            {
                cmd.record_upload(host[src.index], dst, upload);
                if (dst.empty())
                    return -100;
            }
            else
            {
                const int ret = cmd.record_upload_into(host[src.index], dst, upload);
                if (ret != 0)
                    return ret;
            }
        }
        return 0;
    }

    int record(const NetPrivate& net, CudaCompute& cmd, size_t limit)
    {
        // cuBLAS 句柄按流和数学模式复用。只有首次遇到相应层时才在 capture 外准备。
        bool standard = false;
        bool pedantic = false;
        bool gemm = false;
        bool inplace_chain = opt.lightmode && inputs.size() == 1;
        for (int index : order)
        {
            const Layer* layer = net.layers[index];
            const int type = layer->typeindex;
            inplace_chain = inplace_chain && layer->one_blob_only && layer->support_inplace;
            standard |= type == LayerType::Convolution || type == LayerType::Convolution3D || type == LayerType::Deconvolution;
            pedantic |= type == LayerType::Convolution1D || type == LayerType::Deconvolution1D || type == LayerType::SDPA || type == LayerType::MultiHeadAttention;
            gemm |= type == LayerType::Gemm || type == LayerType::MatMul;
        }
        const int prepare_ret = cmd.prepare_cublas(standard, pedantic, gemm);
        if (prepare_ret != 0)
            return prepare_ret;

        size_t input_bytes = 0;
        for (const CudaMat& input : inputs)
        {
            if (input.alloc_bytes >= limit - input_bytes)
                return CudaCompute::BatchDirect;
            input_bytes += input.alloc_bytes;
        }
        const size_t available = (limit - input_bytes) & ~(size_t)255;
        if (!available)
            return CudaCompute::BatchDirect;
        const size_t blas = standard || pedantic || gemm ? (net.cudadev->info.hw_compute_capability_major() >= 9 ? 32u : 4u) << 20 : 0;
        const size_t factor = std::min<size_t>(opt.lightmode ? 12 : 24, order.size() + 1);
        // 单输入原地链通常只读写私有输入，不按输入大小预留工作区。
        // CUB 等实现若需要临时显存，会在试录时报告容量并触发重录。
        size_t capacity = inplace_chain && !blas ? 0 : std::min(available, alignSize(std::max<size_t>(1, input_bytes * factor + blas), 65536));
        std::vector<CudaMat> active(net.blobs.size());
        for (int attempt = 0; attempt < 16; attempt++)
        {
            const int ret = cmd.record_batch(batch, inputs, capacity, [&](cudaStream_t) -> int {
                for (size_t i = 0; i < inputs.size(); i++)
                    active[layout[i].index] = inputs[i];
                for (int index : order)
                {
                    const Layer* layer = net.layers[index];
                    const int result = net.do_forward_layer(layer, active, cmd, layer->featmask ? get_masked_option(opt, layer) : opt);
                    if (result != 0)
                        return result;
                }
                return 0;
            });
            if (ret == CudaCompute::BatchRetry)
            {
                // 放弃试录的所有视图后再扩容。一次性权重初始化也会请求重录。
                for (CudaMat& m : active)
                    m.release();
                if (batch.required > available)
                    return CudaCompute::BatchDirect;
                if (batch.required > capacity)
                    capacity = std::min(available, std::max(capacity * 2, alignSize(batch.required, 65536)));
                else if (batch.required)
                    capacity = std::min(available, alignSize(batch.required, 65536));
                continue;
            }
            if (ret != 0)
                return ret;

            bytes = input_bytes + capacity;
            for (size_t i = 0; i < active.size(); i++)
                if (!active[i].empty())
                    live.emplace_back((int)i, std::move(active[i]));
            active.clear();
            // 多个输出可以共享同一个 refcount（例如 Split），在所有视图就位后计数。
            for (const auto& entry : live)
            {
                int* refs = entry.second.refcount;
                if (!refs)
                    return CudaCompute::BatchDirect;
                owned.emplace_back(refs, NCNN_XADD(refs, 0));
            }
            return 0;
        }
        return CudaCompute::BatchDirect;
    }

    int launch(std::vector<Mat>& host, std::vector<CudaMat>& device, CudaCompute& cmd, int snapshot)
    {
        for (size_t i = 0; i < layout.size(); i++)
        {
            if (!layout[i].device)
                continue;
            const int ret = cmd.record_clone_into(device[layout[i].index], inputs[i], opt);
            if (ret != 0)
                return ret;
        }
        const int ret = cmd.replay_batch(batch);
        if (ret != 0)
            return ret;

        for (const auto& entry : live)
        {
            // 保留同流外部输入的浅拷贝语义，图中的输入地址只供本图使用。
            const CudaMat& dst = entry.second;
            const CudaMat* value = &dst;
            for (size_t i = 0; i < layout.size(); i++)
            {
                if (layout[i].device && !batch.modified[i] && dst.refcount == inputs[i].refcount)
                {
                    const CudaMat& src = device[layout[i].index];
                    if (src.allocator == opt.blob_cudaallocator && src.dims == dst.dims && src.w == dst.w && src.h == dst.h
                        && src.d == dst.d && src.c == dst.c && src.cstep == dst.cstep)
                        value = &src;
                    break;
                }
            }
            device[entry.first] = *value;
        }
        // 同形状的旧输出仍在使用时，让后续结果只保留自身大小的显存。
        // 首帧、普通回读和没有输出积压的热路径均直接返回视图。
        if (snapshot >= 0 && !device[snapshot].empty())
        {
            CudaMat& output = device[snapshot];
            // 保留 KV 等预留行容量，普通紧凑输出才适用单独复制。
            bool unique = output.cstep == alignSize((size_t)output.w * output.h * output.d * output.elemsize, 16) / output.elemsize;
            for (const auto& entry : live)
            {
                if (entry.first != snapshot && entry.second.refcount == output.refcount)
                    unique = false;
            }
            for (size_t i = 0; i < inputs.size(); i++)
                if (!batch.modified[i] && inputs[i].refcount == output.refcount)
                    unique = false;

            if (unique)
            {
                CudaMat compact;
                cmd.record_clone(output, compact, opt);
                if (compact.empty())
                    return -100;
                output = std::move(compact);
            }
        }
        if (opt.lightmode)
        {
            for (const Input& src : layout)
            {
                host[src.index].release();
                device[src.index].release();
            }
        }
        return 0;
    }

    Option opt;
    std::vector<int> order;
    std::vector<Input> layout;
    std::vector<CudaMat> inputs;
    std::vector<std::pair<int, CudaMat> > live;
    std::vector<std::pair<int*, int> > owned;
    size_t bytes = 0;
    bool metadata_only = false;
    CudaCompute::Batch batch;
};

// 池流按模型共用缓存。外部流的缓存随借用命令销毁，只弱引用原模型。
class CudaBatchCache
{
public:
    Mutex lock;
    std::vector<std::shared_ptr<CudaBatchPlan> > plans;
    size_t bytes = 0;
    std::weak_ptr<CudaBatchCache> owner;
};

int NetPrivate::run_cuda_batch(CudaBatchCache& cache, const std::vector<int>& group, int result, std::vector<Mat>& host, std::vector<CudaMat>& device, CudaCompute& cmd, const Option& opt) const
{
    // 纯共享层不会产生设备节点，也不能改变调用方输入的别名关系。
    if (std::all_of(group.begin(), group.end(), [&](int index) {
            const int type = layers[index]->typeindex;
            return type == LayerType::Noop || type == LayerType::Split;
        }))
        return CudaCompute::BatchDirect;

    std::vector<unsigned char> bound(device.size());
    std::vector<CudaBatchPlan::Input> sources;
    for (int index : group)
    {
        const Layer* layer = layers[index];
        const bool kv = (layer->typeindex == LayerType::SDPA || layer->typeindex == LayerType::MultiHeadAttention) && layer->tops.size() == 3;
        for (size_t j = 0; j < layer->bottoms.size(); j++)
        {
            const int i = layer->bottoms[j];
            if (bound[i])
                continue;
            bound[i] = 1;
            const CudaMat& gpu = device[i];
            const Mat& cpu = host[i];
            if (kv && j + 2 >= layer->bottoms.size() && !gpu.dims && !cpu.dims)
                continue; // prefill 的两个空历史输入不绑定地址
            if (gpu.dims)
            {
                const CudaDevice* owner = gpu.allocator ? gpu.allocator->cudadev : nullptr;
                if (owner && owner->info.device_index() != opt.cuda_device_index)
                    return CudaCompute::BatchDirect;
                sources.push_back({i, layer, true, gpu.dims, gpu.w, gpu.h, gpu.d, gpu.c, gpu.elemsize, gpu.cstep});
            }
            else if (cpu.dims && cpu.n == 1 && cpu.elempack == 1)
            {
                sources.push_back({i, layer, false, cpu.dims, cpu.w, cpu.h, cpu.d, cpu.c, cpu.elemsize, cpu.cstep});
            }
            else
                return CudaCompute::BatchDirect;
        }
        for (int i : layer->tops)
        {
            if (host[i].dims || device[i].dims)
                return CudaCompute::BatchDirect;
            bound[i] = 1;
        }
    }
    // MemoryData 可以只依赖模型权重。此时工作区本身是图的第一个绑定。
    // 每条池流同时只由一条命令提交。锁只保护索引，不串行化不同流的录制和执行。
    std::shared_ptr<CudaBatchPlan> plan;
    bool retained = false;
    {
        MutexLockGuard guard(cache.lock);
        size_t selected = cache.plans.size();
        for (size_t i = cache.plans.size(); i != 0; i--)
        {
            const auto& candidate = cache.plans[i - 1];
            if (!candidate->matches(group, sources, opt))
                continue;
            if (!candidate->available())
                retained = true;
            else if (!plan)
            {
                selected = i - 1;
                plan = candidate;
            }
        }
        if (selected < cache.plans.size())
            std::rotate(cache.plans.begin() + selected, cache.plans.begin() + selected + 1, cache.plans.end());
    }
    const int snapshot = retained ? result : -1;
    if (plan)
    {
        if (plan->metadata_only)
            return CudaCompute::BatchDirect;
        const int ret = plan->stage(host, device, cmd, opt);
        if (ret != 0)
            return ret;
        return plan->launch(host, device, cmd, snapshot);
    }

    const size_t limit = std::min<size_t>(cudadev->info.hw_total_global_memory() / 16, 512u << 20);
    size_t reserved = 0;
    for (const auto& source : sources)
    {
        if (!source.device)
            continue;
        const size_t size = device[source.index].alloc_bytes;
        if (size >= limit - reserved)
            return CudaCompute::BatchDirect;
        reserved += size;
    }
    plan = std::make_shared<CudaBatchPlan>();
    plan->opt = opt;
    plan->opt.kvcache_cudaallocator = nullptr;
    plan->order = group;
    plan->layout.swap(sources);
    plan->inputs.resize(plan->layout.size());
    int ret = plan->stage(host, device, cmd, opt);
    if (ret != 0)
        return ret;
    ret = plan->record(*this, cmd, limit);
    if (ret == CudaCompute::BatchDirect || ret == CudaCompute::BatchEmpty)
    {
        // 没有提交推理，逐层路径仍可复用已上传的输入。
        for (size_t i = 0; i < plan->layout.size(); i++)
            if (!plan->layout[i].device)
                device[plan->layout[i].index] = plan->inputs[i];
        if (ret == CudaCompute::BatchDirect)
            return ret;
        // 同形状的空图只记住布局，下次不再试录或申请工作区。
        plan->metadata_only = true;
        plan->inputs.clear();
    }
    else
    {
        if (ret != 0)
            return ret;
        ret = plan->launch(host, device, cmd, snapshot);
        if (ret != 0)
            return ret;
    }

    // 限制不同形状、不同流和仍有外部引用的图数量。在锁外销毁淘汰的图。
    std::vector<std::shared_ptr<CudaBatchPlan> > retired;
    {
        MutexLockGuard guard(cache.lock);
        while (!cache.plans.empty() && (cache.plans.size() >= 8 || cache.bytes + plan->bytes > limit))
        {
            cache.bytes -= cache.plans.front()->bytes;
            retired.push_back(cache.plans.front());
            cache.plans.erase(cache.plans.begin());
        }
        cache.plans.push_back(plan);
        cache.bytes += plan->bytes;
    }
    return plan->metadata_only ? CudaCompute::BatchDirect : 0;
}

int NetPrivate::forward_cuda_batches(int layer_index, int result, std::vector<Mat>& host, std::vector<CudaMat>& device, CudaCompute& cmd, const Option& opt) const
{
    if (!cuda_batches || opt.blob_cudaallocator != cmd.blob_allocator() || opt.workspace_cudaallocator != opt.blob_cudaallocator || !cmd.can_batch())
        return forward_layer(layer_index, host, device, cmd, opt);

    CudaBatchCache* cache = cuda_batches.get();
    if (std::shared_ptr<CudaBatchCache>* local = cmd.borrowed_batch_cache())
    {
        // 同一借用命令用于不同网络或模型重载后，旧图引用的权重地址不再有效。
        if (!*local || (*local)->owner.lock() != cuda_batches)
        {
            *local = std::make_shared<CudaBatchCache>();
            (*local)->owner = cuda_batches;
        }
        cache = local->get();
    }

    // 按原有的深度优先顺序，仅收集还未缓存的依赖。一个多输出层只执行一次。
    std::vector<unsigned char> visited(layers.size());
    std::vector<int> order;
    if (layer_index < 0 || layer_index >= (int)layers.size() || !layers[layer_index])
        return -1;
    // 很深的网络也只在堆上保存尚未遍历的输入，避免逐层递归消耗主机栈。
    std::vector<std::pair<int, size_t> > pending;
    visited[layer_index] = 1;
    pending.emplace_back(layer_index, 0);
    while (!pending.empty())
    {
        const int index = pending.back().first;
        const Layer* layer = layers[index];
        size_t& next = pending.back().second;
        if (next < layer->bottoms.size())
        {
            const int i = layer->bottoms[next++];
            if (i < 0 || i >= (int)blobs.size())
                return -1;
            if (device[i].dims || host[i].dims)
                continue;
            const int producer = blobs[i].producer;
            if (producer < 0 || producer >= (int)layers.size() || !layers[producer] || visited[producer] == 1)
                return -1;
            if (!visited[producer])
            {
                visited[producer] = 1;
                pending.emplace_back(producer, 0);
            }
            continue;
        }
        visited[index] = 2;
        if (layer->typeindex != LayerType::Input)
            order.push_back(index);
        pending.pop_back();
    }

    const auto eligible = [&](const Layer* layer) {
        const int type = layer->typeindex;
        if (!layer->support_cuda || (layer->bottoms.empty() && type != LayerType::MemoryData) || (type & LayerType::CustomBit) || find_overwrite_builtin_layer_index(type) >= 0)
            return false;
        if (type == LayerType::Crop && layer->bottoms.size() > 1)
            return false;
        if (opt.kvcache_cudaallocator)
        {
            // 自定义 KV 的事件和地址归调用方管理，其他 CUDA 段仍然正常批量提交。
            if (type == LayerType::MultiHeadAttention || type == LayerType::SDPA)
                return false;
            for (int index : layer->bottoms)
                if (device[index].allocator == opt.kvcache_cudaallocator)
                    return false;
        }
        if ((type == LayerType::MultiHeadAttention || type == LayerType::SDPA) && layer->tops.size() > 1)
        {
            // 已有预留容量的 KV 必须在原地址追加。空历史和只读历史可按形状重放。
            if (layer->bottoms.size() < 2 || layer->tops.size() != 3)
                return false;
            for (size_t i = layer->bottoms.size() - 2; i < layer->bottoms.size(); ++i)
            {
                const int index = layer->bottoms[i];
                const CudaMat& past = device[index];
                if (!past.empty() && past.allocator == opt.blob_cudaallocator && past.w > 0 && past.cstep / past.w > (size_t)past.h)
                    return false;
                const int producer = blobs[index].producer;
                if (past.empty() && !host[index].dims && producer >= 0 && layers[producer]->typeindex != LayerType::Input)
                    return false;
            }
        }
        return true;
    };

    std::vector<int> group;
    for (size_t pos = 0; pos < order.size();)
    {
        group.clear();
        while (pos < order.size() && eligible(layers[order[pos]]))
            group.push_back(order[pos++]);
        if (group.empty())
            group.push_back(order[pos++]);
        else
        {
            const int ret = run_cuda_batch(*cache, group, pos == order.size() ? result : -1, host, device, cmd, opt);
            if (ret == 0)
                continue;
            if (ret != CudaCompute::BatchDirect)
                return ret;
        }
        for (int index : group)
        {
            const int ret = forward_layer(index, host, device, cmd, opt);
            if (ret != 0)
                return ret;
        }
    }
    return 0;
}
#endif // NCNN_CUDA

#if NCNN_VULKAN
int NetPrivate::forward_layer(int layer_index, std::vector<Mat>& blob_mats, std::vector<VkMat>& blob_mats_gpu, VkCompute& cmd, const Option& opt) const
{
    if (layer_index < 0 || layer_index >= (int)layers.size() || !layers[layer_index])
    {
        NCNN_LOGE("invalid layer index %d", layer_index);
        return -1;
    }

    const Layer* layer = layers[layer_index];

    if (layer->typeindex == LayerType::Input)
        return 0;

    //     NCNN_LOGE("forward_layer %d %d %s", layer->support_vulkan, layer_index, layer->name.c_str());

    bool cmd_submit_and_wait = false;

    // load bottom blobs
    for (size_t i = 0; i < layer->bottoms.size(); i++)
    {
        int bottom_blob_index = layer->bottoms[i];

        if (blob_mats_gpu[bottom_blob_index].dims == 0 && blob_mats[bottom_blob_index].dims == 0)
        {
            int ret = forward_layer(blobs[bottom_blob_index].producer, blob_mats, blob_mats_gpu, cmd, opt);
            if (ret != 0)
                return ret;
        }

        if (layer->support_vulkan)
        {
            if (blob_mats_gpu[bottom_blob_index].dims == 0 && blob_mats[bottom_blob_index].dims != 0)
            {
                // host to buffer
                cmd.record_upload(blob_mats[bottom_blob_index], blob_mats_gpu[bottom_blob_index], opt);

                if (opt.lightmode)
                {
                    // delete after taken in light mode
                    blob_mats[bottom_blob_index].release();
                }
            }
        }
        else
        {
            if (blob_mats[bottom_blob_index].dims == 0 && blob_mats_gpu[bottom_blob_index].dims != 0)
            {
                Option opt_download = opt;
                opt_download.use_packing_layout = layer->support_packing;

                // buffer to host
                cmd.record_download(blob_mats_gpu[bottom_blob_index], blob_mats[bottom_blob_index], opt_download);

                if (opt.lightmode)
                {
                    // delete after taken in light mode
                    blob_mats_gpu[bottom_blob_index].release();
                }

                cmd_submit_and_wait = true;
            }
        }
    }

    // for avoiding driver timeout
    // commit as soon as we collect enough pending
    const uint32_t rough_score = vkdev->info.rough_score();
    uint32_t pending_dispatch_threshold = 32 * 1024; // 32K
    if (rough_score > 75)
    {
        pending_dispatch_threshold = 8 * 1024 * 1024; // 8M
    }
    else if (rough_score > 50)
    {
        pending_dispatch_threshold = 4 * 1024 * 1024; // 4M
    }
    else if (rough_score > 15)
    {
        pending_dispatch_threshold = 1 * 1024 * 1024; // 1M
    }
    else if (rough_score > 10)
    {
        pending_dispatch_threshold = 256 * 1024; // 256K
    }
    if (cmd.pending_dispatch_total() > pending_dispatch_threshold)
    {
        cmd_submit_and_wait = true;
    }

    int ret;
    if (cmd_submit_and_wait)
    {
        ret = cmd.submit_and_wait();

#if NCNN_BENCHMARK
        std::vector<uint64_t> results(layer_index * 2);
        cmd.get_query_pool_results(0, layer_index * 2, results);
        for (int i = 0; i < layer_index; i++)
        {
            uint64_t start = results[i * 2];
            uint64_t end = results[i * 2 + 1];
            if (start == 0 || end == 0)
                continue;

            double duration_us = (end - start) * vkdev->info.timestamp_period() / 1000;
            NCNN_LOGE("%-24s %-30s %8.2lfus    |", layers[i]->type.c_str(), layers[i]->name.c_str(), duration_us);
        }
#endif // NCNN_BENCHMARK

        cmd.reset();
        if (ret != 0)
            return ret;
    }

    if (layer->support_vulkan)
    {
#if NCNN_BENCHMARK
        cmd.record_write_timestamp(layer_index * 2);
#endif
        if (layer->featmask)
        {
            ret = do_forward_layer(layer, blob_mats_gpu, cmd, get_masked_option(opt, layer));
        }
        else
        {
            ret = do_forward_layer(layer, blob_mats_gpu, cmd, opt);
        }
#if NCNN_BENCHMARK
        cmd.record_write_timestamp(layer_index * 2 + 1);
#endif
    }
    else
    {
#if NCNN_BENCHMARK
        double start = get_current_time();
        Mat bottom_blob;
        if (layer->one_blob_only)
        {
            int bottom_blob_index = layer->bottoms[0];
            bottom_blob = blob_mats[bottom_blob_index].shape();
        }
#endif
        ret = do_forward_layer(layer, blob_mats, get_masked_option(opt, layer));
#if NCNN_BENCHMARK
        double end = get_current_time();
        if (layer->one_blob_only)
        {
            int top_blob_index = layer->tops[0];
            benchmark(layer, bottom_blob, blob_mats[top_blob_index], start, end);
        }
        else
        {
            benchmark(layer, start, end);
        }
#endif
    }
    if (ret != 0)
        return ret;

    //     NCNN_LOGE("forward_layer %d %d %s done", layer->support_vulkan, layer_index, layer->name.c_str());

    return 0;
}
#endif // NCNN_VULKAN

static bool is_kvcache_layer(const Layer* layer)
{
    return (layer->typeindex == LayerType::MultiHeadAttention || layer->typeindex == LayerType::SDPA) && layer->tops.size() == 3;
}

int NetPrivate::convert_layout(Mat& bottom_blob, const Layer* layer, const Option& opt) const
{
    if (bottom_blob.empty())
        return 0;

    // 16bit blobs of a network hold the storage type decided by the network option, featmask may opt a layer out of it
    const Option& opt_net = this->opt;

    if (bottom_blob.elembits() == 32)
    {
        // clang-format off
        // *INDENT-OFF*

#if (__ARM_FEATURE_MVE & 2)
        if (opt_net.use_fp16_storage)
        {
            if (opt.use_fp16_storage && layer->support_fp16_storage)
            {
                Mat bottom_blob_fp16;
                cast_float32_to_float16(bottom_blob, bottom_blob_fp16, opt);
                bottom_blob = bottom_blob_fp16;
            }
        }
        else
#endif // (__ARM_FEATURE_MVE & 2)
#if NCNN_ARM82
        if (opt_net.use_fp16_storage && cpu_support_arm_asimdhp())
        {
            if (opt.use_fp16_storage && layer->support_fp16_storage)
            {
                Mat bottom_blob_fp16;
                cast_float32_to_float16(bottom_blob, bottom_blob_fp16, opt);
                bottom_blob = bottom_blob_fp16;
            }
        }
        else
#endif // NCNN_ARM82
#if NCNN_VFPV4
        if (opt_net.use_fp16_storage && !opt_net.use_bf16_storage && cpu_support_arm_vfpv4())
        {
            if (opt.use_fp16_storage && layer->support_fp16_storage)
            {
                Mat bottom_blob_fp16;
                cast_float32_to_float16(bottom_blob, bottom_blob_fp16, opt);
                bottom_blob = bottom_blob_fp16;
            }
        }
        else
#endif // NCNN_VFPV4
#if NCNN_ZFH
        if (opt_net.use_fp16_storage && (ncnn::cpu_support_riscv_zvfh() || (!ncnn::cpu_support_riscv_v() && ncnn::cpu_support_riscv_zfh())))
        {
            if (opt.use_fp16_storage && layer->support_fp16_storage)
            {
                Mat bottom_blob_fp16;
                cast_float32_to_float16(bottom_blob, bottom_blob_fp16, opt);
                bottom_blob = bottom_blob_fp16;
            }
        }
        else
#endif // NCNN_ZFH
#if NCNN_BF16
        if (opt_net.use_bf16_storage)
        {
            if (opt.use_bf16_storage && layer->support_bf16_storage)
            {
                Mat bottom_blob_bf16;
                cast_float32_to_bfloat16(bottom_blob, bottom_blob_bf16, opt);
                bottom_blob = bottom_blob_bf16;
            }
        }
        else
#endif // NCNN_BF16
        {
        }

        // *INDENT-ON*
        // clang-format on

        if (bottom_blob.empty())
            return -100;
    }

    bool cast_fp16_to_fp32 = false;
    bool cast_bf16_to_fp32 = false;
    if (bottom_blob.elembits() == 16)
    {
        // clang-format off
        // *INDENT-OFF*

#if (__ARM_FEATURE_MVE & 2)
        if (opt_net.use_fp16_storage)
        {
            if (!opt.use_fp16_storage || !layer->support_fp16_storage)
                cast_fp16_to_fp32 = true;
        }
        else
#endif // (__ARM_FEATURE_MVE & 2)
#if NCNN_ARM82
        if (opt_net.use_fp16_storage && cpu_support_arm_asimdhp())
        {
            if (!opt.use_fp16_storage || !layer->support_fp16_storage)
                cast_fp16_to_fp32 = true;
        }
        else
#endif // NCNN_ARM82
#if NCNN_VFPV4
        if (opt_net.use_fp16_storage && !opt_net.use_bf16_storage && cpu_support_arm_vfpv4())
        {
            if (!opt.use_fp16_storage || !layer->support_fp16_storage)
                cast_fp16_to_fp32 = true;
        }
        else
#endif // NCNN_VFPV4
#if NCNN_ZFH
        if (opt_net.use_fp16_storage && (ncnn::cpu_support_riscv_zvfh() || (!ncnn::cpu_support_riscv_v() && ncnn::cpu_support_riscv_zfh())))
        {
            if (!opt.use_fp16_storage || !layer->support_fp16_storage)
                cast_fp16_to_fp32 = true;
        }
        else
#endif // NCNN_ZFH
#if NCNN_BF16
        if (opt_net.use_bf16_storage)
        {
            if (!opt.use_bf16_storage || !layer->support_bf16_storage)
                cast_bf16_to_fp32 = true;
        }
        else
#endif // NCNN_BF16
        {
        }

        // *INDENT-ON*
        // clang-format on
    }

    int dst_elempack = 1;
    if (opt.use_packing_layout)
    {
        // resolve dst_elempack
        int dims = bottom_blob.dims;
        int elemcount = 0;
        if (dims == 1) elemcount = bottom_blob.elempack * bottom_blob.w;
        if (dims == 2) elemcount = bottom_blob.elempack * bottom_blob.h;
        if (dims == 3 || dims == 4) elemcount = bottom_blob.elempack * bottom_blob.c;

        int elembits = cast_fp16_to_fp32 || cast_bf16_to_fp32 ? 32 : bottom_blob.elembits();

        if (layer->support_packing)
        {
            // clang-format off
            // *INDENT-OFF*
#if NCNN_ARM86SVE
            // layers with fixed neon packing disable support_packing for wider sve vectors
            const int vlenb = ncnn::cpu_arm_sve_vlenb();
            if (vlenb > 16 && (elembits == 32 || elembits == 16 || elembits == 8))
            {
                const int packn = vlenb * 8 / elembits;
                if (elemcount % packn == 0)
                    dst_elempack = packn;
            }
            else
#endif // NCNN_ARM86SVE
            if (elembits == 32)
            {
#if NCNN_AVX512
                if (elemcount % 16 == 0 && ncnn::cpu_support_x86_avx512())
                    dst_elempack = 16;
                else if (elemcount % 8 == 0 && ncnn::cpu_support_x86_avx())
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_AVX
                if (elemcount % 8 == 0 && ncnn::cpu_support_x86_avx())
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_RVV || NCNN_XTHEADVECTOR
                const int packn = ncnn::cpu_riscv_vlenb() / 4;
                if (elemcount % packn == 0)
                    dst_elempack = packn;
#elif NCNN_LASX
                if (elemcount % 8 == 0 && ncnn::cpu_support_loongarch_lasx())
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#else
                if (elemcount % 4 == 0)
                    dst_elempack = 4;
#endif
            }
            else if (elembits == 16)
            {
#if NCNN_ARM82
                if (elemcount % 8 == 0 && ncnn::cpu_support_arm_asimdhp() && opt.use_fp16_arithmetic && layer->support_fp16_storage)
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_AVX512
                if (elemcount % 16 == 0 && ncnn::cpu_support_x86_avx512())
                    dst_elempack = 16;
                else if (elemcount % 8 == 0 && ncnn::cpu_support_x86_avx())
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_AVX
                if (elemcount % 8 == 0 && ncnn::cpu_support_x86_avx())
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_RVV || NCNN_XTHEADVECTOR
                const int packn = ncnn::cpu_riscv_vlenb() / 2;
                if (elemcount % packn == 0)
                    dst_elempack = packn;
#elif NCNN_LASX
                if (elemcount % 8 == 0 && ncnn::cpu_support_loongarch_lasx() && opt.use_bf16_storage && layer->support_bf16_storage)
                    dst_elempack = 8;
                else if (elemcount % 8 == 0 && ncnn::cpu_support_loongarch_lsx() && opt.use_bf16_storage && layer->support_bf16_storage)
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_LSX
                if (elemcount % 8 == 0 && ncnn::cpu_support_loongarch_lsx() && opt.use_bf16_storage && layer->support_bf16_storage)
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#elif NCNN_MSA || NCNN_MXU2
                if (elemcount % 8 == 0 && (ncnn::cpu_support_mips_msa() || ncnn::cpu_support_mips_mxu2()) && opt.use_bf16_storage && layer->support_bf16_storage)
                    dst_elempack = 8;
                else if (elemcount % 4 == 0)
                    dst_elempack = 4;
#else
                if (elemcount % 4 == 0)
                    dst_elempack = 4;
#endif
            }
            else if (elembits == 8)
            {
#if NCNN_RVV || NCNN_XTHEADVECTOR
                const int packn = ncnn::cpu_riscv_vlenb() / 1;
                if (elemcount % packn == 0)
                    dst_elempack = packn;
#else
                if (elemcount % 8 == 0)
                    dst_elempack = 8;
#endif
            }
            // *INDENT-ON*
            // clang-format on

            if (layer->support_any_packing)
            {
                // layer handles pack/unpack
                dst_elempack = std::min(dst_elempack, bottom_blob.elempack);
            }
        }
    }

    if (bottom_blob.elempack != dst_elempack)
    {
        Mat bottom_blob_packed;
        convert_packing(bottom_blob, bottom_blob_packed, dst_elempack, opt);
        bottom_blob = bottom_blob_packed;

        if (bottom_blob.empty())
            return -100;
    }

    if (cast_fp16_to_fp32)
    {
        Mat bottom_blob_fp32;
        cast_float16_to_float32(bottom_blob, bottom_blob_fp32, opt);
        bottom_blob = bottom_blob_fp32;

        if (bottom_blob.empty())
            return -100;
    }
#if NCNN_BF16
    if (cast_bf16_to_fp32)
    {
        Mat bottom_blob_fp32;
        cast_bfloat16_to_float32(bottom_blob, bottom_blob_fp32, opt);
        bottom_blob = bottom_blob_fp32;

        if (bottom_blob.empty())
            return -100;
    }
#endif

    return 0;
}

#if NCNN_VULKAN
int NetPrivate::convert_layout(VkMat& bottom_blob, const Layer* layer, VkCompute& cmd, const Option& opt) const
{
    if (bottom_blob.empty())
        return 0;

    int dst_elempack = 1;
    if (layer->support_vulkan_packing)
    {
        // resolve dst_elempack
        int dims = bottom_blob.dims;
        int elemcount = 0;
        if (dims == 1) elemcount = bottom_blob.elempack * bottom_blob.w;
        if (dims == 2) elemcount = bottom_blob.elempack * bottom_blob.h;
        if (dims == 3 || dims == 4) elemcount = bottom_blob.elempack * bottom_blob.c;

        if (elemcount % 4 == 0)
            dst_elempack = 4;

        if (layer->support_vulkan_any_packing)
        {
            // layer handles pack/unpack
            dst_elempack = bottom_blob.elempack;
        }
    }

    if (bottom_blob.elempack != dst_elempack)
    {
        VkMat bottom_blob_packed;
        vkdev->convert_packing(bottom_blob, bottom_blob_packed, dst_elempack, cmd, opt);
        bottom_blob = bottom_blob_packed;

        if (bottom_blob.empty())
            return -100;
    }

    return 0;
}
#endif // NCNN_VULKAN

int NetPrivate::do_forward_layer(const Layer* layer, std::vector<Mat>& blob_mats, const Option& opt) const
{
    if (layer->one_blob_only)
    {
        int bottom_blob_index = layer->bottoms[0];
        int top_blob_index = layer->tops[0];

        Mat& bottom_blob_ref = blob_mats[bottom_blob_index];
        Mat bottom_blob;

        if (opt.lightmode)
        {
            // deep copy for inplace forward if data is shared
            if (layer->support_inplace && *bottom_blob_ref.refcount != 1)
            {
                bottom_blob = bottom_blob_ref.clone(opt.blob_allocator);
                if (bottom_blob.empty())
                    return -100;
            }
        }
        if (bottom_blob.dims == 0)
        {
            bottom_blob = bottom_blob_ref;
        }

        int ret = convert_layout(bottom_blob, layer, opt);
        if (ret != 0)
            return ret;

#if NCNN_BATCH
        // batch forward
        if (bottom_blob.n > 1 && !layer->support_batch)
        {
            const int B = bottom_blob.n;

            if (opt.lightmode && layer->support_inplace)
            {
                for (int b = 0; b < B; b++)
                {
                    Mat batch_view = bottom_blob.batch(b);
                    int ret = layer->forward_inplace(batch_view, opt);
                    if (ret != 0)
                        return ret;
                }

                // store top blob (whole batch, inplace modified)
                blob_mats[top_blob_index] = bottom_blob;
            }
            else
            {
                Mat top_batch;
                for (int b = 0; b < B; b++)
                {
                    Mat bottom_b = bottom_blob.batch(b);
                    Mat top_b;
                    int ret = layer->forward(bottom_b, top_b, opt);
                    if (ret != 0)
                        return ret;

                    if (b == 0)
                    {
                        top_batch.create_like(top_b, B, opt.blob_allocator);
                        if (top_batch.empty())
                            return -100;
                    }

                    memcpy(top_batch.batch(b), top_b, top_b.total() * top_b.elemsize);
                }

                // store top blob
                blob_mats[top_blob_index] = top_batch;
            }

            if (opt.lightmode || (opt.kvcache_allocator && bottom_blob.allocator == opt.kvcache_allocator))
            {
                blob_mats[bottom_blob_index].release();
            }
        }
        if (bottom_blob.n == 1 || layer->support_batch)
#endif // NCNN_BATCH
        {
            // forward
            if (opt.lightmode && layer->support_inplace)
            {
                Mat& bottom_top_blob = bottom_blob;
                int ret = layer->forward_inplace(bottom_top_blob, opt);
                if (ret != 0)
                    return ret;

                // store top blob
                blob_mats[top_blob_index] = bottom_top_blob;
            }
            else
            {
                Mat top_blob;
                int ret = layer->forward(bottom_blob, top_blob, opt);
                if (ret != 0)
                    return ret;

                // store top blob
                blob_mats[top_blob_index] = top_blob;
            }

            if (opt.lightmode || (opt.kvcache_allocator && bottom_blob.allocator == opt.kvcache_allocator))
            {
                blob_mats[bottom_blob_index].release();
            }
        }
    }
    else
    {
        std::vector<Mat> bottom_blobs(layer->bottoms.size());
        for (size_t i = 0; i < layer->bottoms.size(); i++)
        {
            int bottom_blob_index = layer->bottoms[i];

            Mat& bottom_blob_ref = blob_mats[bottom_blob_index];
            bottom_blobs[i].release();

            if (opt.lightmode)
            {
                // deep copy for inplace forward if data is shared
                if (layer->support_inplace && *bottom_blob_ref.refcount != 1)
                {
                    bottom_blobs[i] = bottom_blob_ref.clone(opt.blob_allocator);
                    if (bottom_blobs[i].empty())
                        return -100;
                }
            }
            if (bottom_blobs[i].dims == 0)
            {
                bottom_blobs[i] = bottom_blob_ref;
            }

            // the last two inputs carry the previous cache in its native layout
            if (i + 2 >= bottom_blobs.size() && is_kvcache_layer(layer))
                continue;

            int ret = convert_layout(bottom_blobs[i], layer, opt);
            if (ret != 0)
                return ret;
        }

#if NCNN_BATCH
        // detect batch
        int B = 1;
        for (size_t i = 0; i < bottom_blobs.size(); i++)
        {
            if (bottom_blobs[i].n > 1)
            {
                B = bottom_blobs[i].n;
                break;
            }
        }
        if (B > 1 && !layer->support_batch)
        {
            for (size_t i = 0; i < bottom_blobs.size(); i++)
            {
                if (bottom_blobs[i].n > 1 && bottom_blobs[i].n != B)
                {
                    NCNN_LOGE("layer %d batch size mismatch, bottom %d has batch %d but expected %d", layer->typeindex, (int)i, bottom_blobs[i].n, B);
                    return -1;
                }
            }

            std::vector<Mat> top_batches(layer->tops.size());
            for (int b = 0; b < B; b++)
            {
                std::vector<Mat> bottom_b(bottom_blobs.size());
                for (size_t i = 0; i < bottom_blobs.size(); i++)
                {
                    bottom_b[i] = bottom_blobs[i].n > 1 ? bottom_blobs[i].batch(b) : bottom_blobs[i];
                }

                std::vector<Mat> top_b(layer->tops.size());
                int ret = layer->forward(bottom_b, top_b, opt);
                if (ret != 0)
                    return ret;

                if (b == 0)
                {
                    for (size_t i = 0; i < top_batches.size(); i++)
                    {
                        top_batches[i].create_like(top_b[i], B, opt.blob_allocator);
                        if (top_batches[i].empty())
                            return -100;
                    }
                }

                for (size_t i = 0; i < top_batches.size(); i++)
                {
                    memcpy(top_batches[i].batch(b), top_b[i], top_b[i].total() * top_b[i].elemsize);
                }
            }

            // store top blobs
            for (size_t i = 0; i < layer->tops.size(); i++)
            {
                int top_blob_index = layer->tops[i];
                blob_mats[top_blob_index] = top_batches[i];
            }

            if (opt.lightmode)
            {
                for (size_t i = 0; i < layer->bottoms.size(); i++)
                {
                    int bottom_blob_index = layer->bottoms[i];
                    blob_mats[bottom_blob_index].release();
                }
            }
        }
        if (B == 1 || layer->support_batch)
#endif // NCNN_BATCH
        {
            // forward
            if (opt.lightmode && layer->support_inplace)
            {
                std::vector<Mat>& bottom_top_blobs = bottom_blobs;
                int ret = layer->forward_inplace(bottom_top_blobs, opt);
                if (ret != 0)
                    return ret;

                // store top blobs
                for (size_t i = 0; i < layer->tops.size(); i++)
                {
                    int top_blob_index = layer->tops[i];

                    blob_mats[top_blob_index] = bottom_top_blobs[i];
                }
            }
            else
            {
                std::vector<Mat> top_blobs(layer->tops.size());
                int ret = layer->forward(bottom_blobs, top_blobs, opt);
                if (ret != 0)
                    return ret;

                // store top blobs
                for (size_t i = 0; i < layer->tops.size(); i++)
                {
                    int top_blob_index = layer->tops[i];

                    blob_mats[top_blob_index] = top_blobs[i];
                }
            }

            if (opt.lightmode || opt.kvcache_allocator)
            {
                for (size_t i = 0; i < layer->bottoms.size(); i++)
                {
                    if (opt.lightmode || bottom_blobs[i].allocator == opt.kvcache_allocator)
                        blob_mats[layer->bottoms[i]].release();
                }
            }
        }
    }

    return 0;
}

#if NCNN_CUDA
int NetPrivate::do_forward_layer(const Layer* layer, std::vector<CudaMat>& blob_mats_cuda, CudaCompute& cmd, const Option& opt) const
{
    const bool inplace = opt.lightmode && layer->support_inplace;
    if (layer->one_blob_only)
    {
        int bottom_blob_index = layer->bottoms[0];
        int top_blob_index = layer->tops[0];

        CudaMat& bottom_blob_ref = blob_mats_cuda[bottom_blob_index];
        if (bottom_blob_ref.empty())
            return -1;

        CudaMat bottom_blob;
        // 共享输入必须先在计算流上复制，避免原地写入影响其他分支
        if (inplace && !cmd.writable(bottom_blob_ref))
        {
            cmd.record_clone(bottom_blob_ref, bottom_blob, opt);
            if (bottom_blob.empty())
                return -100;
        }
        else
        {
            bottom_blob = bottom_blob_ref;
        }

        if (inplace)
        {
            CudaMat& bottom_top_blob = bottom_blob;
            int ret = layer->forward_inplace(bottom_top_blob, cmd, opt);
            if (ret != 0)
                return ret;

            blob_mats_cuda[top_blob_index] = bottom_top_blob;
        }
        else
        {
            CudaMat top_blob;
            int ret = layer->forward(bottom_blob, top_blob, cmd, opt);
            if (ret != 0)
                return ret;

            blob_mats_cuda[top_blob_index] = top_blob;
        }

        if (bottom_blob_index != top_blob_index &&
            (opt.lightmode || (opt.kvcache_cudaallocator && bottom_blob.allocator == opt.kvcache_cudaallocator)))
        {
            blob_mats_cuda[bottom_blob_index].release();
        }
    }
    else
    {
        std::vector<CudaMat> bottom_blobs(layer->bottoms.size());
        for (size_t i = 0; i < layer->bottoms.size(); i++)
        {
            int bottom_blob_index = layer->bottoms[i];

            const CudaMat& bottom_blob_ref = blob_mats_cuda[bottom_blob_index];
            if (inplace && !bottom_blob_ref.empty() && !cmd.writable(bottom_blob_ref))
            {
                cmd.record_clone(bottom_blob_ref, bottom_blobs[i], opt);
                if (bottom_blobs[i].empty())
                    return -100;
            }
            else
            {
                bottom_blobs[i] = bottom_blob_ref;
            }
        }

        if (inplace)
        {
            std::vector<CudaMat>& bottom_top_blobs = bottom_blobs;
            int ret = layer->forward_inplace(bottom_top_blobs, cmd, opt);
            if (ret != 0)
                return ret;
            if (bottom_top_blobs.size() < layer->tops.size())
                return -1;

            for (size_t i = 0; i < layer->tops.size(); i++)
            {
                int top_blob_index = layer->tops[i];
                blob_mats_cuda[top_blob_index] = bottom_top_blobs[i];
            }
        }
        else
        {
            std::vector<CudaMat> top_blobs(layer->tops.size());
            int ret = layer->forward(bottom_blobs, top_blobs, cmd, opt);
            if (ret != 0)
                return ret;
            if (top_blobs.size() < layer->tops.size())
                return -1;

            for (size_t i = 0; i < layer->tops.size(); i++)
            {
                int top_blob_index = layer->tops[i];
                blob_mats_cuda[top_blob_index] = top_blobs[i];
            }
        }

        if (opt.lightmode || opt.kvcache_cudaallocator)
        {
            for (size_t i = 0; i < layer->bottoms.size(); i++)
            {
                // 输入与输出使用同一索引时，保留刚写入的结果
                const int bottom_blob_index = layer->bottoms[i];
                if (std::find(layer->tops.begin(), layer->tops.end(), bottom_blob_index) != layer->tops.end())
                    continue;

                CudaMat& bottom_blob = blob_mats_cuda[bottom_blob_index];
                if (opt.lightmode || bottom_blob.allocator == opt.kvcache_cudaallocator)
                    bottom_blob.release();
            }
        }
    }

    return 0;
}
#endif // NCNN_CUDA

#if NCNN_VULKAN
int NetPrivate::do_forward_layer(const Layer* layer, std::vector<VkMat>& blob_mats_gpu, VkCompute& cmd, const Option& opt) const
{
    if (layer->one_blob_only)
    {
        // load bottom blob
        int bottom_blob_index = layer->bottoms[0];
        int top_blob_index = layer->tops[0];

        VkMat& bottom_blob_ref = blob_mats_gpu[bottom_blob_index];
        VkMat bottom_blob;

        if (opt.lightmode)
        {
            // deep copy for inplace forward if data is shared
            if (layer->support_inplace && *bottom_blob_ref.refcount != 1)
            {
                cmd.record_clone(bottom_blob_ref, bottom_blob, opt);
                //                     NCNN_LOGE("clone %p[+%lu] %p[+%lu]", bottom_blob_ref.buffer(), bottom_blob_ref.buffer_offset(), bottom_blob.buffer(), bottom_blob.buffer_offset());
            }
        }
        if (bottom_blob.dims == 0)
        {
            bottom_blob = bottom_blob_ref;
        }

        int ret = convert_layout(bottom_blob, layer, cmd, opt);
        if (ret != 0)
            return ret;

#if NCNN_BATCH
        // batch forward
        if (bottom_blob.n > 1 && !layer->support_batch)
        {
            const int B = bottom_blob.n;

            if (opt.lightmode && layer->support_inplace)
            {
                for (int b = 0; b < B; b++)
                {
                    VkMat batch_view = bottom_blob.batch(b);
                    int ret = layer->forward_inplace(batch_view, cmd, opt);
                    if (ret != 0)
                        return ret;
                }

                blob_mats_gpu[top_blob_index] = bottom_blob;
            }
            else
            {
                VkMat top_batch;
                for (int b = 0; b < B; b++)
                {
                    VkMat bottom_b = bottom_blob.batch(b);
                    VkMat top_b;
                    int ret = layer->forward(bottom_b, top_b, cmd, opt);
                    if (ret != 0)
                        return ret;

                    if (b == 0)
                    {
                        top_batch.create_like(top_b, B, opt.blob_vkallocator);
                        if (top_batch.empty())
                            return -100;
                    }

                    VkMat top_batch_slot = top_batch.batch(b);
                    cmd.record_clone(top_b, top_batch_slot, opt);
                }

                blob_mats_gpu[top_blob_index] = top_batch;
            }

            if (opt.lightmode || (opt.kvcache_vkallocator && bottom_blob.allocator == opt.kvcache_vkallocator))
            {
                blob_mats_gpu[bottom_blob_index].release();
            }
        }
        if (bottom_blob.n == 1 || layer->support_batch)
#endif // NCNN_BATCH
        {
            // forward
            if (opt.lightmode && layer->support_inplace)
            {
                VkMat& bottom_top_blob = bottom_blob;
                int ret = layer->forward_inplace(bottom_top_blob, cmd, opt);
                if (ret != 0)
                    return ret;

                // store top blob
                blob_mats_gpu[top_blob_index] = bottom_top_blob;
            }
            else
            {
                VkMat top_blob;
                int ret = layer->forward(bottom_blob, top_blob, cmd, opt);
                if (ret != 0)
                    return ret;

                // store top blob
                blob_mats_gpu[top_blob_index] = top_blob;
            }

            if (opt.lightmode || (opt.kvcache_vkallocator && bottom_blob.allocator == opt.kvcache_vkallocator))
            {
                blob_mats_gpu[bottom_blob_index].release();
            }
        }
    }
    else
    {
        // load bottom blobs
        std::vector<VkMat> bottom_blobs(layer->bottoms.size());
        for (size_t i = 0; i < layer->bottoms.size(); i++)
        {
            int bottom_blob_index = layer->bottoms[i];

            VkMat& bottom_blob_ref = blob_mats_gpu[bottom_blob_index];
            bottom_blobs[i].release();

            if (opt.lightmode)
            {
                // deep copy for inplace forward if data is shared
                if (layer->support_inplace && *bottom_blob_ref.refcount != 1)
                {
                    cmd.record_clone(bottom_blob_ref, bottom_blobs[i], opt);
                    //                         NCNN_LOGE("clone %p[+%lu] %p[+%lu]", bottom_blob_ref.buffer(), bottom_blob_ref.buffer_offset(), bottom_blobs[i].buffer(), bottom_blobs[i].buffer_offset());
                }
            }
            if (bottom_blobs[i].dims == 0)
            {
                bottom_blobs[i] = bottom_blob_ref;
            }

            // native caches are pack1, a cache uploaded from mat may need unpacking
            if (i + 2 >= bottom_blobs.size() && is_kvcache_layer(layer) && bottom_blobs[i].elempack == 1)
                continue;

            int ret = convert_layout(bottom_blobs[i], layer, cmd, opt);
            if (ret != 0)
                return ret;
        }

#if NCNN_BATCH
        // detect batch
        int B = 1;
        for (size_t i = 0; i < bottom_blobs.size(); i++)
        {
            if (bottom_blobs[i].n > 1)
            {
                B = bottom_blobs[i].n;
                break;
            }
        }
        if (B > 1 && !layer->support_batch)
        {
            for (size_t i = 0; i < bottom_blobs.size(); i++)
            {
                if (bottom_blobs[i].n > 1 && bottom_blobs[i].n != B)
                {
                    NCNN_LOGE("layer %d batch size mismatch, bottom %d has batch %d but expected %d", layer->typeindex, (int)i, bottom_blobs[i].n, B);
                    return -1;
                }
            }

            std::vector<VkMat> top_batches(layer->tops.size());
            for (int b = 0; b < B; b++)
            {
                std::vector<VkMat> bottom_b(bottom_blobs.size());
                for (size_t i = 0; i < bottom_blobs.size(); i++)
                {
                    bottom_b[i] = bottom_blobs[i].n > 1 ? bottom_blobs[i].batch(b) : bottom_blobs[i];
                }

                std::vector<VkMat> top_b(layer->tops.size());
                int ret = layer->forward(bottom_b, top_b, cmd, opt);
                if (ret != 0)
                    return ret;

                if (b == 0)
                {
                    for (size_t i = 0; i < top_batches.size(); i++)
                    {
                        top_batches[i].create_like(top_b[i], B, opt.blob_vkallocator);
                        if (top_batches[i].empty())
                            return -100;
                    }
                }

                for (size_t i = 0; i < top_batches.size(); i++)
                {
                    VkMat top_batch_slot = top_batches[i].batch(b);
                    cmd.record_clone(top_b[i], top_batch_slot, opt);
                }
            }

            for (size_t i = 0; i < layer->tops.size(); i++)
            {
                int top_blob_index = layer->tops[i];
                blob_mats_gpu[top_blob_index] = top_batches[i];
            }

            if (opt.lightmode)
            {
                for (size_t i = 0; i < layer->bottoms.size(); i++)
                {
                    int bottom_blob_index = layer->bottoms[i];
                    blob_mats_gpu[bottom_blob_index].release();
                }
            }
        }
        if (B == 1 || layer->support_batch)
#endif // NCNN_BATCH
        {
            // forward
            if (opt.lightmode && layer->support_inplace)
            {
                std::vector<VkMat>& bottom_top_blobs = bottom_blobs;
                int ret = layer->forward_inplace(bottom_top_blobs, cmd, opt);
                if (ret != 0)
                    return ret;

                // store top blobs
                for (size_t i = 0; i < layer->tops.size(); i++)
                {
                    int top_blob_index = layer->tops[i];

                    blob_mats_gpu[top_blob_index] = bottom_top_blobs[i];
                }
            }
            else
            {
                std::vector<VkMat> top_blobs(layer->tops.size());
                int ret = layer->forward(bottom_blobs, top_blobs, cmd, opt);
                if (ret != 0)
                    return ret;

                // store top blobs
                for (size_t i = 0; i < layer->tops.size(); i++)
                {
                    int top_blob_index = layer->tops[i];

                    blob_mats_gpu[top_blob_index] = top_blobs[i];
                }
            }

            if (opt.lightmode || opt.kvcache_vkallocator)
            {
                for (size_t i = 0; i < layer->bottoms.size(); i++)
                {
                    if (opt.lightmode || bottom_blobs[i].allocator == opt.kvcache_vkallocator)
                        blob_mats_gpu[layer->bottoms[i]].release();
                }
            }
        }
    }

    return 0;
}
#endif // NCNN_VULKAN

#if NCNN_VALIDATION
int NetPrivate::check_graph_cycles() const
{
    // 0 = unvisited, 1 = visiting, 2 = finished
    std::vector<unsigned char> state(layers.size(), 0);
    std::vector<size_t> next_bottom(layers.size(), 0);
    std::vector<int> stack;

    for (size_t i = 0; i < layers.size(); i++)
    {
        if (state[i] != 0)
            continue;

        state[i] = 1;
        stack.push_back((int)i);
        while (!stack.empty())
        {
            const int layer_index = stack.back();
            const Layer* layer = layers[layer_index];
            size_t& j = next_bottom[layer_index];
            if (j == layer->bottoms.size())
            {
                state[layer_index] = 2;
                stack.pop_back();
                continue;
            }

            const int bottom_blob_index = layer->bottoms[j++];
            const int producer = blobs[bottom_blob_index].producer;
            if (producer == -1)
                continue;

            if (state[producer] == 1)
            {
                NCNN_LOGE("cyclic dependency at layer %d bottom blob %d producer %d", layer_index, bottom_blob_index, producer);
                return -1;
            }
            if (state[producer] == 0)
            {
                state[producer] = 1;
                stack.push_back(producer);
            }
        }
    }

    return 0;
}
#endif // NCNN_VALIDATION

void NetPrivate::update_input_output_indexes()
{
    input_blob_indexes.clear();
    output_blob_indexes.clear();

    for (size_t i = 0; i < layers.size(); i++)
    {
        if (layers[i]->typeindex == LayerType::Input)
        {
            for (size_t j = 0; j < layers[i]->tops.size(); j++)
            {
                int blob_index = layers[i]->tops[j];
                input_blob_indexes.push_back(blob_index);
            }
        }
    }

    for (size_t i = 0; i < blobs.size(); i++)
    {
        if (blobs[i].producer != -1 && blobs[i].consumer == -1)
        {
            output_blob_indexes.push_back(i);
        }
    }
}

#if NCNN_STRING
void NetPrivate::update_input_output_names()
{
    input_blob_names.clear();
    output_blob_names.clear();

    for (size_t i = 0; i < input_blob_indexes.size(); i++)
    {
        int blob_index = input_blob_indexes[i];
        input_blob_names.push_back(blobs[blob_index].name.c_str());
    }

    for (size_t i = 0; i < output_blob_indexes.size(); i++)
    {
        int blob_index = output_blob_indexes[i];
        output_blob_names.push_back(blobs[blob_index].name.c_str());
    }
}
#endif // NCNN_STRING

Net::Net()
    : d(new NetPrivate(opt))
{
}

Net::~Net()
{
    clear();

    delete d;
}

Net::Net(const Net&)
    : d(0)
{
}

Net& Net::operator=(const Net&)
{
    return *this;
}

#if NCNN_STRING
int Net::register_custom_layer(const char* type, layer_creator_func creator, layer_destroyer_func destroyer, void* userdata)
{
    int typeindex = layer_to_index(type);
    if (typeindex != -1)
    {
        NCNN_LOGE("overwrite built-in layer type %s", type);

        for (size_t i = 0; i < d->overwrite_builtin_layer_registry.size(); i++)
        {
            if (d->overwrite_builtin_layer_registry[i].typeindex == typeindex)
            {
                NCNN_LOGE("overwrite existing overwritten built-in layer index %d", typeindex);

                d->overwrite_builtin_layer_registry[i].creator = creator;
                d->overwrite_builtin_layer_registry[i].destroyer = destroyer;
                d->overwrite_builtin_layer_registry[i].userdata = userdata;
                return 0;
            }
        }

        struct overwrite_builtin_layer_registry_entry entry = {typeindex, creator, destroyer, userdata};
        d->overwrite_builtin_layer_registry.push_back(entry);
        return 0;
    }

    int custom_index = custom_layer_to_index(type);
    if (custom_index == -1)
    {
        struct custom_layer_registry_entry entry = {type, creator, destroyer, userdata};
        d->custom_layer_registry.push_back(entry);
    }
    else
    {
        NCNN_LOGE("overwrite existing custom layer type %s", type);
        d->custom_layer_registry[custom_index].name = type;
        d->custom_layer_registry[custom_index].creator = creator;
        d->custom_layer_registry[custom_index].destroyer = destroyer;
        d->custom_layer_registry[custom_index].userdata = userdata;
    }

    return 0;
}
#endif // NCNN_STRING

int Net::register_custom_layer(int index, layer_creator_func creator, layer_destroyer_func destroyer, void* userdata)
{
#if NCNN_VALIDATION
    if (index < 0)
        return -1;
#endif // NCNN_VALIDATION

    int custom_index = index & ~LayerType::CustomBit;
    if (index == custom_index)
    {
        NCNN_LOGE("overwrite built-in layer type %d", index);

        for (size_t i = 0; i < d->overwrite_builtin_layer_registry.size(); i++)
        {
            if (d->overwrite_builtin_layer_registry[i].typeindex == index)
            {
                NCNN_LOGE("overwrite existing overwritten built-in layer index %d", index);

                d->overwrite_builtin_layer_registry[i].creator = creator;
                d->overwrite_builtin_layer_registry[i].destroyer = destroyer;
                d->overwrite_builtin_layer_registry[i].userdata = userdata;
                return 0;
            }
        }

        struct overwrite_builtin_layer_registry_entry entry = {index, creator, destroyer, userdata};
        d->overwrite_builtin_layer_registry.push_back(entry);
        return 0;
    }

#if NCNN_VALIDATION
    if (custom_index >= max_net_count)
        return -1;
#endif // NCNN_VALIDATION

    if ((int)d->custom_layer_registry.size() <= custom_index)
    {
#if NCNN_STRING
        struct custom_layer_registry_entry dummy = {"", 0, 0, 0};
#else
        struct custom_layer_registry_entry dummy = {0, 0, 0};
#endif // NCNN_STRING
        d->custom_layer_registry.resize(custom_index + 1, dummy);
    }

    if (d->custom_layer_registry[custom_index].creator)
    {
        NCNN_LOGE("overwrite existing custom layer index %d", custom_index);
    }

    d->custom_layer_registry[custom_index].creator = creator;
    d->custom_layer_registry[custom_index].destroyer = destroyer;
    d->custom_layer_registry[custom_index].userdata = userdata;
    return 0;
}

#if NCNN_STRING
static int scan_net_value(const DataReader& dr, int& value)
{
    char token[32];
    if (dr.scan("%31s", token) != 1)
        return 0;

#if NCNN_VALIDATION
    if (strlen(token) == 31)
    {
        char suffix[2];
        if (dr.scan("%1[^ \t\r\n\v\f]", suffix) == 1)
            return 0;
    }
#endif // NCNN_VALIDATION

    const char* p = token;
    const bool negative = *p == '-';
    if (*p == '-' || *p == '+') p++;
    if (!*p)
        return 0;

    unsigned int v = 0;
#if NCNN_VALIDATION
    const unsigned int limit = negative ? (unsigned int)INT_MAX + 1u : (unsigned int)INT_MAX;
#endif // NCNN_VALIDATION
    for (; *p; p++)
    {
        if (*p < '0' || *p > '9')
            return 0;

        const unsigned int digit = *p - '0';
#if NCNN_VALIDATION
        if (v > (limit - digit) / 10)
            return 0;
#endif // NCNN_VALIDATION
        v = v * 10 + digit;
    }

    value = negative ? (v == (unsigned int)INT_MAX + 1u ? INT_MIN : -(int)v) : (int)v;
    return 1;
}

static int scan_net_value(const DataReader& dr, char (&value)[256])
{
    if (dr.scan("%255s", value) != 1)
        return 0;

#if NCNN_VALIDATION
    if (strlen(value) == 255)
    {
        char suffix[2];
        if (dr.scan("%1[^ \t\r\n\v\f]", suffix) == 1)
            return 0;
    }
#endif // NCNN_VALIDATION

    return 1;
}
#endif // NCNN_STRING

int NetPrivate::load_shape_hints(Layer* layer, const ParamDict& pd)
{
    const int type = pd.type(30);
    if (type == 0)
        return 0;
#if NCNN_VALIDATION
    if (type != 4 && type != 5)
        return -1;
#endif // NCNN_VALIDATION

    const Mat shape_hints = pd.get(30, Mat());
    const int top_count = (int)layer->tops.size();
    if (shape_hints.empty() || top_count == 0)
        return 0;

#if NCNN_VALIDATION
    if (shape_hints.w % top_count != 0)
        return -1;
#endif // NCNN_VALIDATION
    const int step = shape_hints.w / top_count;
#if NCNN_VALIDATION
    if (step != 4 && step != 5)
        return -1;
#endif // NCNN_VALIDATION

    const int* p = shape_hints;
    for (int j = 0; j < top_count; j++, p += step)
    {
        const int dims = p[0];
#if NCNN_VALIDATION
        if (dims < 0 || dims > 4 || (dims == 4 && step != 5))
            return -1;
#endif // NCNN_VALIDATION
        if (dims == 0)
            continue;

        const int w = p[1];
        const int h = dims >= 2 ? p[2] : 1;
        const int d = dims == 4 ? p[3] : 1;
        const int c = dims >= 3 ? p[step - 1] : 1;
#if NCNN_VALIDATION
        if (w < 0 || h < 0 || d < 0 || c < 0)
            return -1;

        // check the byte size and channel alignment before constructing the shape
        size_t size = (size_t)w;
        const size_t limit = ((size_t)-1 - 15) / 4;
        if (size > limit || (h != 0 && size > limit / h))
            return -1;
        size *= h;
        if (d != 0 && size > limit / d)
            return -1;
        size *= d;
        size = alignSize(size * 4, 16) / 4;
        if (c != 0 && size > ((size_t)-1 / 4) / c)
            return -1;
#endif // NCNN_VALIDATION
        Blob& blob = blobs[layer->tops[j]];
        if (dims == 1) blob.shape = Mat(w, (void*)0, 4u, 1);
        if (dims == 2) blob.shape = Mat(w, h, (void*)0, 4u, 1);
        if (dims == 3) blob.shape = Mat(w, h, c, (void*)0, 4u, 1);
        if (dims == 4) blob.shape = Mat(w, h, d, c, (void*)0, 4u, 1);
    }

    return 0;
}

#if NCNN_STRING
int Net::load_param(const DataReader& dr)
{
    clear();

#define SCAN_VALUE(v)                     \
    if (scan_net_value(dr, v) != 1)       \
    {                                     \
        NCNN_LOGE("parse " #v " failed"); \
        d->clear_layers();                \
        return -1;                        \
    }

    int magic = 0;
    SCAN_VALUE(magic)
    if (magic != 7767517)
    {
        NCNN_LOGE("param is too old, please regenerate");
        return -1;
    }

    // parse
    int layer_count = 0;
    int blob_count = 0;
    SCAN_VALUE(layer_count)
    SCAN_VALUE(blob_count)
#if NCNN_VALIDATION
    if (layer_count <= 0 || blob_count <= 0 || layer_count > max_net_count || blob_count > max_net_count)
    {
        NCNN_LOGE("invalid layer_count or blob_count");
        return -1;
    }
#endif // NCNN_VALIDATION

    d->layers.resize((size_t)layer_count);
    d->blobs.resize((size_t)blob_count);

#if NCNN_CUDA
    ScopedCudaDevice device_scope;
    if (opt.use_cuda)
    {
        if (opt.use_vulkan_compute)
        {
            NCNN_LOGE("Select only one GPU backend per Net: CUDA or Vulkan.");
            d->clear_layers();
            return -1;
        }

        if (!d->cudadev)
        {
            int device_index = opt.cuda_device_index;
            if (device_index < 0 || device_index >= get_gpu_count_cuda())
                device_index = get_default_gpu_index_cuda();

            d->cudadev = get_gpu_device_cuda(device_index);
        }
        if (!d->cudadev || !d->cudadev->is_valid() || device_scope.select(d->cudadev->info.device_index()) != 0)
            opt.use_cuda = false;
    }
    if (opt.use_cuda)
    {
        opt.cuda_device_index = d->cudadev->info.device_index();
        opt.use_fp16_packed = false;
        opt.use_bf16_packed = false;
        opt.use_int8_packed = false;

        for (size_t i = 0; i <= d->cuda_extra_devices.size(); i++)
        {
            const CudaGpuInfo& info = i == 0 ? d->cudadev->info : d->cuda_extra_devices[i - 1]->info;
            if (!info.support_fp16_storage()) opt.use_fp16_storage = false;
            if (!info.support_fp16_arithmetic()) opt.use_fp16_arithmetic = false;
            if (!info.support_bf16_storage()) opt.use_bf16_storage = false;
            if (!info.support_int8_storage()) opt.use_int8_storage = false;
            if (!info.support_int8_arithmetic()) opt.use_int8_arithmetic = false;
            if (!info.support_tf32_tensor_core()) opt.use_tf32_arithmetic = false;
        }

        if (!opt.use_fp16_storage) opt.use_fp16_arithmetic = false;
        if (!opt.use_int8_storage) opt.use_int8_arithmetic = false;
    }
#endif

#if NCNN_VULKAN
    if (opt.use_vulkan_compute)
    {
        if (!d->vkdev)
        {
            int device_index = opt.vulkan_device_index;
            if (device_index < 0 || device_index >= get_gpu_count())
                device_index = get_default_gpu_index();

            d->vkdev = get_gpu_device(device_index);
        }
        if (!d->vkdev || !d->vkdev->is_valid()) opt.use_vulkan_compute = false; // no valid vulkan device, fallback to cpu
    }
    if (opt.use_vulkan_compute)
    {
        // sanitize use options
        if (!d->vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
        if (!d->vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
        if (!d->vkdev->info.support_int16_storage()) opt.use_int16_storage = false;
        if (!d->vkdev->info.support_fp16_uniform()) opt.use_fp16_uniform = false;
        if (!d->vkdev->info.support_fp16_arithmetic()) opt.use_fp16_arithmetic = false;
        if (!d->vkdev->info.support_int8_packed()) opt.use_int8_packed = false;
        if (!d->vkdev->info.support_int8_storage()) opt.use_int8_storage = false;
        if (!d->vkdev->info.support_int8_uniform()) opt.use_int8_uniform = false;
        if (!d->vkdev->info.support_int8_arithmetic()) opt.use_int8_arithmetic = false;
        if (!d->vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
        if (!d->vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;
        if (!d->vkdev->info.support_cooperative_matrix()) opt.use_cooperative_matrix = false;
        if (!d->vkdev->info.support_subgroup_ops()) opt.use_subgroup_ops = false;

        // shader local memory optimization
        if (!d->vkdev->info.prefer_shader_local_memory()) opt.use_shader_local_memory = false;

        // fp16a makes no sense when fp16 storage disabled
        if (!opt.use_fp16_packed && !opt.use_fp16_storage) opt.use_fp16_arithmetic = false;

        // int8a makes no sense when int8 storage disabled
        if (!opt.use_int8_packed && !opt.use_int8_storage) opt.use_int8_arithmetic = false;

        // fp16 uniform makes no sense when fp16 arithmetic disabled
        if (!opt.use_fp16_arithmetic) opt.use_fp16_uniform = false;
    }
    else
    {
        // fp16a makes no sense when fp16 storage disabled
        if (!opt.use_fp16_storage) opt.use_fp16_arithmetic = false;
    }
#endif // NCNN_VULKAN

    ParamDict pd;

    int blob_index = 0;
    for (int i = 0; i < layer_count; i++)
    {
        char layer_type[256];
        char layer_name[256];
        int bottom_count = 0;
        int top_count = 0;
        SCAN_VALUE(layer_type)
        SCAN_VALUE(layer_name)
        SCAN_VALUE(bottom_count)
        SCAN_VALUE(top_count)

#if NCNN_VALIDATION
        if (bottom_count < 0 || top_count < 0 || bottom_count > max_net_count || top_count > max_net_count)
        {
            NCNN_LOGE("invalid bottom_count or top_count %d %d", bottom_count, top_count);
            d->clear_layers();
            return -1;
        }
#endif // NCNN_VALIDATION

        const int typeindex = layer_to_index(layer_type);
        Layer* layer = create_overwrite_builtin_layer(layer_type);
        if (!layer && d->find_overwrite_builtin_layer_index(typeindex) != -1)
        {
            NCNN_LOGE("create overwritten layer %s failed", layer_type);
            d->clear_layers();
            return -1;
        }
#if NCNN_CUDA
        if (!layer && opt.use_cuda && d->cudadev)
        {
            layer = create_layer_cuda(typeindex);
        }
#endif
#if NCNN_VULKAN
        if (!layer && opt.use_vulkan_compute && d->vkdev)
        {
            layer = create_layer_vulkan(typeindex);
        }
#endif // NCNN_VULKAN
        if (!layer)
        {
            layer = create_layer_cpu(typeindex);
        }
        if (!layer)
        {
            layer = create_custom_layer(layer_type);
        }
        if (!layer)
        {
            NCNN_LOGE("layer %s not exists or registered", layer_type);
            d->clear_layers();
            return -1;
        }

#if NCNN_CUDA
        if (opt.use_cuda)
            layer->cudadev = d->cudadev;
#endif
#if NCNN_VULKAN
        if (opt.use_vulkan_compute)
            layer->vkdev = d->vkdev;
#endif // NCNN_VULKAN

        layer->type = std::string(layer_type);
        layer->name = std::string(layer_name);
        //         NCNN_LOGE("new layer %d %s", i, layer_name);

        d->layers[i] = layer;

        layer->bottoms.resize(bottom_count);
        for (int j = 0; j < bottom_count; j++)
        {
            char bottom_name[256];
            SCAN_VALUE(bottom_name)

            int bottom_blob_index = find_blob_index_by_name(bottom_name);
            if (bottom_blob_index == -1)
            {
#if NCNN_VALIDATION
                if (blob_index >= blob_count)
                {
                    NCNN_LOGE("too many blobs at layer %d bottom %d", i, j);
                    d->clear_layers();
                    return -1;
                }
#endif // NCNN_VALIDATION

                Blob& blob = d->blobs[blob_index];

                bottom_blob_index = blob_index;

                blob.name = std::string(bottom_name);
                //                 NCNN_LOGE("new blob %s", bottom_name);

                blob_index++;
            }

            Blob& blob = d->blobs[bottom_blob_index];

            blob.consumer = i;

            layer->bottoms[j] = bottom_blob_index;
        }

        // text tops always use fresh slots, so bottoms can only refer to earlier
        // producers or external inputs
        // reusing top slots would require cycle checks
        layer->tops.resize(top_count);
        for (int j = 0; j < top_count; j++)
        {
#if NCNN_VALIDATION
            if (blob_index >= blob_count)
            {
                NCNN_LOGE("too many blobs at layer %d top %d", i, j);
                d->clear_layers();
                return -1;
            }
#endif // NCNN_VALIDATION

            Blob& blob = d->blobs[blob_index];

            char blob_name[256];
            SCAN_VALUE(blob_name)

            blob.name = std::string(blob_name);
            //             NCNN_LOGE("new blob %s", blob_name);

            blob.producer = i;

            layer->tops[j] = blob_index;

            blob_index++;
        }

        int layer_support_vulkan = layer->support_vulkan;

        // layer specific params
        int pdlr = pd.load_param(dr);
        if (pdlr != 0)
        {
            NCNN_LOGE("ParamDict load_param %d %s failed", i, layer_name);
            d->clear_layers();
            return -1;
        }

        // pull out top shape hints
        if (d->load_shape_hints(layer, pd) != 0)
        {
            NCNN_LOGE("invalid shape hints at layer %d", i);
            d->clear_layers();
            return -1;
        }

        // pull out layer specific feature disabled set
#if NCNN_VALIDATION
        const int featmask_type = pd.type(31);
        if (featmask_type != 0 && featmask_type != 1 && featmask_type != 2)
        {
            NCNN_LOGE("invalid feature mask at layer %d", i);
            d->clear_layers();
            return -1;
        }
#endif // NCNN_VALIDATION
        layer->featmask = pd.get(31, 0);

        int lr = layer->load_param(pd);
        if (lr != 0)
        {
            NCNN_LOGE("layer load_param %d %s failed", i, layer_name);
            d->clear_layers();
            return -1;
        }

        Option opt1 = get_masked_option(opt, layer);

        if (layer_support_vulkan && (!layer->support_vulkan || !opt1.use_vulkan_compute))
        {
            // vulkan layer cannot handle these param, recreate cpu layer
            Layer* layer_cpu = create_overwrite_builtin_layer(layer_type);
            if (!layer_cpu && d->find_overwrite_builtin_layer_index(typeindex) != -1)
            {
                NCNN_LOGE("create overwritten layer %s failed", layer_type);
                d->clear_layers();
                return -1;
            }
            if (!layer_cpu)
            {
                layer_cpu = create_layer_cpu(typeindex);
            }
            if (!layer_cpu)
            {
                layer_cpu = create_custom_layer(layer_type);
            }
            if (!layer_cpu)
            {
                NCNN_LOGE("layer %s not exists or registered", layer_type);
                d->clear_layers();
                return -1;
            }

            layer_cpu->type = layer->type;
            layer_cpu->name = layer->name;
            layer_cpu->bottoms = layer->bottoms;
            layer_cpu->tops = layer->tops;
            layer_cpu->bottom_shapes = layer->bottom_shapes;
            layer_cpu->top_shapes = layer->top_shapes;
            layer_cpu->featmask = layer->featmask;

            int lr = layer_cpu->load_param(pd);
            if (lr != 0)
            {
                NCNN_LOGE("layer load_param %d %s failed", i, layer_name);
                d->destroy_layer(layer_cpu);
                d->clear_layers();
                return -1;
            }

            d->destroy_layer(layer);
            layer = layer_cpu;
            d->layers[i] = layer;
        }

#if NCNN_VALIDATION
        if (layer->typeindex != LayerType::Input && layer->one_blob_only && (bottom_count != 1 || top_count != 1))
        {
            NCNN_LOGE("invalid bottom_count or top_count for one_blob_only layer %d", i);
            d->clear_layers();
            return -1;
        }
#endif // NCNN_VALIDATION

        // set bottom and top shape hints
        layer->bottom_shapes.resize(bottom_count);
        for (int j = 0; j < bottom_count; j++)
        {
            const Mat& shape = d->blobs[layer->bottoms[j]].shape;

            if (layer->support_vulkan && layer->support_vulkan_packing && opt1.use_vulkan_compute)
            {
                // use packed shape hint for vulkan layer
                const int dims = shape.dims;

                int elempack = 0;
                if (dims == 1) elempack = shape.w % 4 == 0 ? 4 : 1;
                if (dims == 2) elempack = shape.h % 4 == 0 ? 4 : 1;
                if (dims == 3 || dims == 4) elempack = shape.c % 4 == 0 ? 4 : 1;

                size_t elemsize;
                if (opt1.use_fp16_storage || opt1.use_fp16_packed || opt1.use_bf16_storage || opt1.use_bf16_packed)
                {
                    elemsize = elempack * 2u;
                }
                else
                {
                    elemsize = elempack * 4u;
                }

                Mat shape_packed;
                if (dims == 1) shape_packed = Mat(shape.w / elempack, (void*)0, elemsize, elempack);
                if (dims == 2) shape_packed = Mat(shape.w, shape.h / elempack, (void*)0, elemsize, elempack);
                if (dims == 3) shape_packed = Mat(shape.w, shape.h, shape.c / elempack, (void*)0, elemsize, elempack);
                if (dims == 4) shape_packed = Mat(shape.w, shape.h, shape.d, shape.c / elempack, (void*)0, elemsize, elempack);

                layer->bottom_shapes[j] = shape_packed;
            }
            else
            {
                layer->bottom_shapes[j] = shape;
            }
        }

        layer->top_shapes.resize(top_count);
        for (int j = 0; j < top_count; j++)
        {
            const Mat& shape = d->blobs[layer->tops[j]].shape;

            if (layer->support_vulkan && layer->support_vulkan_packing && opt1.use_vulkan_compute)
            {
                // use packed shape hint for vulkan layer
                const int dims = shape.dims;

                int elempack = 0;
                if (dims == 1) elempack = shape.w % 4 == 0 ? 4 : 1;
                if (dims == 2) elempack = shape.h % 4 == 0 ? 4 : 1;
                if (dims == 3 || dims == 4) elempack = shape.c % 4 == 0 ? 4 : 1;

                size_t elemsize;
                if (opt1.use_fp16_storage || opt1.use_fp16_packed || opt1.use_bf16_storage || opt1.use_bf16_packed)
                {
                    elemsize = elempack * 2u;
                }
                else
                {
                    elemsize = elempack * 4u;
                }

                Mat shape_packed;
                if (dims == 1) shape_packed = Mat(shape.w / elempack, (void*)0, elemsize, elempack);
                if (dims == 2) shape_packed = Mat(shape.w, shape.h / elempack, (void*)0, elemsize, elempack);
                if (dims == 3) shape_packed = Mat(shape.w, shape.h, shape.c / elempack, (void*)0, elemsize, elempack);
                if (dims == 4) shape_packed = Mat(shape.w, shape.h, shape.d, shape.c / elempack, (void*)0, elemsize, elempack);

                layer->top_shapes[j] = shape_packed;
            }
            else
            {
                layer->top_shapes[j] = shape;
            }
        }
    }

    d->update_input_output_indexes();
    d->update_input_output_names();

    NCNN_LOGE("=== Loaded Layers ===");
    for (size_t i = 0; i < d->layers.size(); i++)
    {
        Layer* layer = d->layers[i];
        if (!layer) continue;
        NCNN_LOGE("layer %zu: type=%s, name=%s", i, layer->type.c_str(), layer->name.c_str());

#if NCNN_CUDA
        if (layer->support_cuda)
            NCNN_LOGE(" -> this layer is CUDA version");
#endif
    }
    NCNN_LOGE("=====================\n");

#undef SCAN_VALUE
    return 0;
}
#endif // NCNN_STRING

int Net::load_param_bin(const DataReader& dr)
{
    clear();

#if __BIG_ENDIAN__
#define READ_VALUE(buf)                            \
    if (dr.read(&buf, sizeof(buf)) != sizeof(buf)) \
    {                                              \
        NCNN_LOGE("read " #buf " failed");         \
        d->clear_layers();                         \
        return -1;                                 \
    }                                              \
    if (sizeof(buf) == 2)                          \
        swap_endianness_16(&buf);                  \
    if (sizeof(buf) == 4)                          \
        swap_endianness_32(&buf);
#else
#define READ_VALUE(buf)                            \
    if (dr.read(&buf, sizeof(buf)) != sizeof(buf)) \
    {                                              \
        NCNN_LOGE("read " #buf " failed");         \
        d->clear_layers();                         \
        return -1;                                 \
    }
#endif

    int magic = 0;
    READ_VALUE(magic)
    if (magic != 7767517)
    {
        NCNN_LOGE("param is too old, please regenerate");
        return -1;
    }

    int layer_count = 0;
    int blob_count = 0;
    READ_VALUE(layer_count)
    READ_VALUE(blob_count)
#if NCNN_VALIDATION
    if (layer_count <= 0 || blob_count <= 0 || layer_count > max_net_count || blob_count > max_net_count)
    {
        NCNN_LOGE("invalid layer_count or blob_count");
        return -1;
    }
#endif // NCNN_VALIDATION

    d->layers.resize(layer_count);
    d->blobs.resize(blob_count);

#if NCNN_CUDA
    ScopedCudaDevice device_scope;
    if (opt.use_cuda)
    {
        if (opt.use_vulkan_compute)
        {
            NCNN_LOGE("Select only one GPU backend per Net: CUDA or Vulkan.");
            d->clear_layers();
            return -1;
        }

        if (!d->cudadev)
        {
            int device_index = opt.cuda_device_index;
            if (device_index < 0 || device_index >= get_gpu_count_cuda())
                device_index = get_default_gpu_index_cuda();

            d->cudadev = get_gpu_device_cuda(device_index);
        }
        if (!d->cudadev || !d->cudadev->is_valid() || device_scope.select(d->cudadev->info.device_index()) != 0)
            opt.use_cuda = false;
    }
    if (opt.use_cuda)
    {
        opt.cuda_device_index = d->cudadev->info.device_index();
        opt.use_fp16_packed = false;
        opt.use_bf16_packed = false;
        opt.use_int8_packed = false;

        for (size_t i = 0; i <= d->cuda_extra_devices.size(); i++)
        {
            const CudaGpuInfo& info = i == 0 ? d->cudadev->info : d->cuda_extra_devices[i - 1]->info;
            if (!info.support_fp16_storage()) opt.use_fp16_storage = false;
            if (!info.support_fp16_arithmetic()) opt.use_fp16_arithmetic = false;
            if (!info.support_bf16_storage()) opt.use_bf16_storage = false;
            if (!info.support_int8_storage()) opt.use_int8_storage = false;
            if (!info.support_int8_arithmetic()) opt.use_int8_arithmetic = false;
            if (!info.support_tf32_tensor_core()) opt.use_tf32_arithmetic = false;
        }

        if (!opt.use_fp16_storage) opt.use_fp16_arithmetic = false;
        if (!opt.use_int8_storage) opt.use_int8_arithmetic = false;
    }
#endif

#if NCNN_VULKAN
    if (opt.use_vulkan_compute)
    {
        if (!d->vkdev)
        {
            int device_index = opt.vulkan_device_index;
            if (device_index < 0 || device_index >= get_gpu_count())
                device_index = get_default_gpu_index();

            d->vkdev = get_gpu_device(device_index);
        }
        if (!d->vkdev || !d->vkdev->is_valid()) opt.use_vulkan_compute = false; // no valid vulkan device, fallback to cpu
    }
    if (opt.use_vulkan_compute)
    {
        // sanitize use options
        if (!d->vkdev->info.support_fp16_packed()) opt.use_fp16_packed = false;
        if (!d->vkdev->info.support_fp16_storage()) opt.use_fp16_storage = false;
        if (!d->vkdev->info.support_int16_storage()) opt.use_int16_storage = false;
        if (!d->vkdev->info.support_fp16_uniform()) opt.use_fp16_uniform = false;
        if (!d->vkdev->info.support_fp16_arithmetic()) opt.use_fp16_arithmetic = false;
        if (!d->vkdev->info.support_int8_packed()) opt.use_int8_packed = false;
        if (!d->vkdev->info.support_int8_storage()) opt.use_int8_storage = false;
        if (!d->vkdev->info.support_int8_uniform()) opt.use_int8_uniform = false;
        if (!d->vkdev->info.support_int8_arithmetic()) opt.use_int8_arithmetic = false;
        if (!d->vkdev->info.support_bf16_packed()) opt.use_bf16_packed = false;
        if (!d->vkdev->info.support_bf16_storage()) opt.use_bf16_storage = false;
        if (!d->vkdev->info.support_cooperative_matrix()) opt.use_cooperative_matrix = false;
        if (!d->vkdev->info.support_subgroup_ops()) opt.use_subgroup_ops = false;

        // shader local memory optimization
        if (!d->vkdev->info.prefer_shader_local_memory()) opt.use_shader_local_memory = false;

        // fp16a makes no sense when fp16 storage disabled
        if (!opt.use_fp16_packed && !opt.use_fp16_storage) opt.use_fp16_arithmetic = false;

        // int8a makes no sense when int8 storage disabled
        if (!opt.use_int8_packed && !opt.use_int8_storage) opt.use_int8_arithmetic = false;

        // fp16 uniform makes no sense when fp16 arithmetic disabled
        if (!opt.use_fp16_arithmetic) opt.use_fp16_uniform = false;
    }
    else
    {
        // fp16a makes no sense when fp16 storage disabled
        if (!opt.use_fp16_storage) opt.use_fp16_arithmetic = false;
    }
#endif // NCNN_VULKAN

    ParamDict pd;

    for (int i = 0; i < layer_count; i++)
    {
        int typeindex;
        int bottom_count;
        int top_count;
        READ_VALUE(typeindex)
        READ_VALUE(bottom_count)
        READ_VALUE(top_count)

#if NCNN_VALIDATION
        if (typeindex < 0)
        {
            NCNN_LOGE("invalid layer type %d", typeindex);
            d->clear_layers();
            return -1;
        }

        if (bottom_count < 0 || top_count < 0 || bottom_count > max_net_count || top_count > max_net_count)
        {
            NCNN_LOGE("invalid bottom_count or top_count %d %d", bottom_count, top_count);
            d->clear_layers();
            return -1;
        }
#endif // NCNN_VALIDATION

        Layer* layer = create_overwrite_builtin_layer(typeindex);
        if (!layer && d->find_overwrite_builtin_layer_index(typeindex) != -1)
        {
            NCNN_LOGE("create overwritten layer %d failed", typeindex);
            d->clear_layers();
            return -1;
        }
#if NCNN_CUDA
        if (!layer && opt.use_cuda && d->cudadev)
        {
            layer = create_layer_cuda(typeindex);
        }
#endif
#if NCNN_VULKAN
        if (!layer && opt.use_vulkan_compute && d->vkdev)
        {
            layer = create_layer_vulkan(typeindex);
        }
#endif // NCNN_VULKAN
        if (!layer)
        {
            layer = create_layer_cpu(typeindex);
        }
        if (!layer && (typeindex & LayerType::CustomBit))
        {
            int custom_index = typeindex & ~LayerType::CustomBit;
            layer = create_custom_layer(custom_index);
        }
        if (!layer)
        {
            NCNN_LOGE("layer %d not exists or registered", typeindex);
            d->clear_layers();
            return -1;
        }

#if NCNN_CUDA
        if (opt.use_cuda)
            layer->cudadev = d->cudadev;
#endif
#if NCNN_VULKAN
        if (opt.use_vulkan_compute)
            layer->vkdev = d->vkdev;
#endif // NCNN_VULKAN

        //         layer->type = std::string(layer_type);
        //         layer->name = std::string(layer_name);
        //         NCNN_LOGE("new layer %d", typeindex);

        d->layers[i] = layer;

        layer->bottoms.resize(bottom_count);
        for (int j = 0; j < bottom_count; j++)
        {
            int bottom_blob_index;
            READ_VALUE(bottom_blob_index)

#if NCNN_VALIDATION
            if (bottom_blob_index < 0 || bottom_blob_index >= blob_count)
            {
                NCNN_LOGE("layer %d invalid bottom_blob_index %d", i, bottom_blob_index);
                d->clear_layers();
                return -1;
            }
#endif // NCNN_VALIDATION

            Blob& blob = d->blobs[bottom_blob_index];

            blob.consumer = i;

            layer->bottoms[j] = bottom_blob_index;
        }

        layer->tops.resize(top_count);
        for (int j = 0; j < top_count; j++)
        {
            int top_blob_index;
            READ_VALUE(top_blob_index)

#if NCNN_VALIDATION
            if (top_blob_index < 0 || top_blob_index >= blob_count)
            {
                NCNN_LOGE("layer %d invalid top_blob_index %d", i, top_blob_index);
                d->clear_layers();
                return -1;
            }
#endif // NCNN_VALIDATION

            Blob& blob = d->blobs[top_blob_index];

            //             blob.name = std::string(blob_name);
            //             NCNN_LOGE("new blob %s", blob_name);

            blob.producer = i;

            layer->tops[j] = top_blob_index;
        }

        int layer_support_vulkan = layer->support_vulkan;

        // layer specific params
        int pdlr = pd.load_param_bin(dr);
        if (pdlr != 0)
        {
            NCNN_LOGE("ParamDict load_param_bin %d failed", i);
            d->clear_layers();
            return -1;
        }

        // pull out top shape hints
        if (d->load_shape_hints(layer, pd) != 0)
        {
            NCNN_LOGE("invalid shape hints at layer %d", i);
            d->clear_layers();
            return -1;
        }

        // pull out layer specific feature disabled set
#if NCNN_VALIDATION
        const int featmask_type = pd.type(31);
        if (featmask_type != 0 && featmask_type != 1 && featmask_type != 2)
        {
            NCNN_LOGE("invalid feature mask at layer %d", i);
            d->clear_layers();
            return -1;
        }
#endif // NCNN_VALIDATION
        layer->featmask = pd.get(31, 0);

        int lr = layer->load_param(pd);
        if (lr != 0)
        {
            NCNN_LOGE("layer load_param %d failed", i);
            d->clear_layers();
            return -1;
        }

        Option opt1 = get_masked_option(opt, layer);

        if (layer_support_vulkan && (!layer->support_vulkan || !opt1.use_vulkan_compute))
        {
            // vulkan layer cannot handle these param, recreate cpu layer
            Layer* layer_cpu = create_overwrite_builtin_layer(typeindex);
            if (!layer_cpu && d->find_overwrite_builtin_layer_index(typeindex) != -1)
            {
                NCNN_LOGE("create overwritten layer %d failed", typeindex);
                d->clear_layers();
                return -1;
            }
            if (!layer_cpu)
            {
                layer_cpu = create_layer_cpu(typeindex);
            }
            if (!layer_cpu && (typeindex & LayerType::CustomBit))
            {
                int custom_index = typeindex & ~LayerType::CustomBit;
                layer_cpu = create_custom_layer(custom_index);
            }
            if (!layer_cpu)
            {
                NCNN_LOGE("layer %d not exists or registered", typeindex);
                d->clear_layers();
                return -1;
            }

            layer_cpu->bottoms = layer->bottoms;
            layer_cpu->tops = layer->tops;
            layer_cpu->bottom_shapes = layer->bottom_shapes;
            layer_cpu->top_shapes = layer->top_shapes;
            layer_cpu->featmask = layer->featmask;

            int lr = layer_cpu->load_param(pd);
            if (lr != 0)
            {
                NCNN_LOGE("layer load_param %d failed", i);
                d->destroy_layer(layer_cpu);
                d->clear_layers();
                return -1;
            }

            d->destroy_layer(layer);
            layer = layer_cpu;
            d->layers[i] = layer;
        }

#if NCNN_VALIDATION
        if (layer->typeindex != LayerType::Input && layer->one_blob_only && (bottom_count != 1 || top_count != 1))
        {
            NCNN_LOGE("invalid bottom_count or top_count for one_blob_only layer %d", i);
            d->clear_layers();
            return -1;
        }
#endif // NCNN_VALIDATION

        // set bottom and top shape hints
        layer->bottom_shapes.resize(bottom_count);
        for (int j = 0; j < bottom_count; j++)
        {
            const Mat& shape = d->blobs[layer->bottoms[j]].shape;

            if (layer->support_vulkan && layer->support_vulkan_packing && opt1.use_vulkan_compute)
            {
                // use packed shape hint for vulkan layer
                const int dims = shape.dims;

                int elempack = 0;
                if (dims == 1) elempack = shape.w % 4 == 0 ? 4 : 1;
                if (dims == 2) elempack = shape.h % 4 == 0 ? 4 : 1;
                if (dims == 3 || dims == 4) elempack = shape.c % 4 == 0 ? 4 : 1;

                size_t elemsize;
                if (opt1.use_fp16_storage || opt1.use_fp16_packed || opt1.use_bf16_storage || opt1.use_bf16_packed)
                {
                    elemsize = elempack * 2u;
                }
                else
                {
                    elemsize = elempack * 4u;
                }

                Mat shape_packed;
                if (dims == 1) shape_packed = Mat(shape.w / elempack, (void*)0, elemsize, elempack);
                if (dims == 2) shape_packed = Mat(shape.w, shape.h / elempack, (void*)0, elemsize, elempack);
                if (dims == 3) shape_packed = Mat(shape.w, shape.h, shape.c / elempack, (void*)0, elemsize, elempack);
                if (dims == 4) shape_packed = Mat(shape.w, shape.h, shape.d, shape.c / elempack, (void*)0, elemsize, elempack);

                layer->bottom_shapes[j] = shape_packed;
            }
            else
            {
                layer->bottom_shapes[j] = shape;
            }
        }

        layer->top_shapes.resize(top_count);
        for (int j = 0; j < top_count; j++)
        {
            const Mat& shape = d->blobs[layer->tops[j]].shape;

            if (layer->support_vulkan && layer->support_vulkan_packing && opt1.use_vulkan_compute)
            {
                // use packed shape hint for vulkan layer
                const int dims = shape.dims;

                int elempack = 0;
                if (dims == 1) elempack = shape.w % 4 == 0 ? 4 : 1;
                if (dims == 2) elempack = shape.h % 4 == 0 ? 4 : 1;
                if (dims == 3 || dims == 4) elempack = shape.c % 4 == 0 ? 4 : 1;

                size_t elemsize;
                if (opt1.use_fp16_storage || opt1.use_fp16_packed || opt1.use_bf16_storage || opt1.use_bf16_packed)
                {
                    elemsize = elempack * 2u;
                }
                else
                {
                    elemsize = elempack * 4u;
                }

                Mat shape_packed;
                if (dims == 1) shape_packed = Mat(shape.w / elempack, (void*)0, elemsize, elempack);
                if (dims == 2) shape_packed = Mat(shape.w, shape.h / elempack, (void*)0, elemsize, elempack);
                if (dims == 3) shape_packed = Mat(shape.w, shape.h, shape.c / elempack, (void*)0, elemsize, elempack);
                if (dims == 4) shape_packed = Mat(shape.w, shape.h, shape.d, shape.c / elempack, (void*)0, elemsize, elempack);

                layer->top_shapes[j] = shape_packed;
            }
            else
            {
                layer->top_shapes[j] = shape;
            }
        }
    }

#if NCNN_VALIDATION
    if (d->check_graph_cycles() != 0)
    {
        d->clear_layers();
        return -1;
    }
#endif // NCNN_VALIDATION

    d->update_input_output_indexes();

#undef READ_VALUE
    return 0;
}

int Net::load_model(const DataReader& dr)
{
    if (d->layers.empty())
    {
        NCNN_LOGE("network graph not ready");
        return -1;
    }

    int layer_count = (int)d->layers.size();

    // load file
    int ret = 0;

#if NCNN_CUDA
    d->cuda_batches.reset();
    ScopedCudaDevice device_scope;
    std::unique_ptr<CudaTransfer> cmd_upload_cuda;
    Option opt_upload_cuda = opt;

    if (opt.use_cuda)
    {
        if (device_scope.select(d->cudadev) != 0)
            return -1;

        cmd_upload_cuda.reset(new CudaTransfer(d->cudadev));

        opt_upload_cuda.cuda_device_index = d->cudadev->info.device_index();
        opt_upload_cuda.blob_allocator = 0;
        opt_upload_cuda.workspace_allocator = 0;
        opt_upload_cuda.blob_cudaallocator = 0;
        opt_upload_cuda.workspace_cudaallocator = 0;
    }
#endif

#if NCNN_VULKAN
    ncnn::VkTransfer* cmd_upload = 0;
    Option opt_upload = opt;

    if (opt.use_vulkan_compute)
    {
        if (!opt.pipeline_cache)
        {
            if (!d->pipeline_cache)
                d->pipeline_cache = new PipelineCache(d->vkdev);
            opt.pipeline_cache = d->pipeline_cache;
        }

        // create gpu device allocator if null
        if (!d->weight_vkallocator)
        {
            d->weight_vkallocator = new VkWeightAllocator(d->vkdev, opt.use_weights_in_host_memory);
            d->weight_vkallocator->set_weight_file_directory(d->weight_file_directory.c_str());
            d->weight_vkallocator->set_weights_in_disk(opt.use_weights_in_disk);
            if (opt.use_weights_in_disk)
            {
                d->weight_vkallocator->set_weight_memory_limit(opt.weight_device_memory_limit, opt.weight_host_memory_limit);
            }
        }
        if (!d->weight_staging_vkallocator)
        {
            d->weight_staging_vkallocator = new VkWeightStagingAllocator(d->vkdev);
        }

        cmd_upload = new ncnn::VkTransfer(d->vkdev);

        opt_upload.blob_allocator = 0;
        opt_upload.workspace_allocator = 0;
        opt_upload.blob_vkallocator = d->weight_vkallocator;
        opt_upload.workspace_vkallocator = d->weight_vkallocator;
        opt_upload.staging_vkallocator = d->weight_staging_vkallocator;
    }
#endif // NCNN_VULKAN

    ModelBinFromDataReader mb(dr);
    for (int i = 0; i < layer_count; i++)
    {
        Layer* layer = d->layers[i];

        //Here we found inconsistent content in the parameter file.
        if (!layer)
        {
            NCNN_LOGE("load_model error at layer %d, parameter file has inconsistent content.", i);
            ret = -1;
            break;
        }

        int lret = layer->load_model(mb);
        if (lret != 0)
        {
#if NCNN_STRING
            NCNN_LOGE("load_model error at layer %d, model content.", i);
            NCNN_LOGE("lret == %d", lret);
            NCNN_LOGE("layer load_model %d %s failed", i, layer->name.c_str());
#else
            NCNN_LOGE("layer load_model %d failed", i);
#endif
            ret = -1;
            break;
        }

        Option opt1 = get_masked_option(opt, layer);

        int cret = layer->create_pipeline(opt1);
        if (cret != 0)
        {
#if NCNN_STRING
            NCNN_LOGE("layer create_pipeline %d %s failed", i, layer->name.c_str());
#else
            NCNN_LOGE("layer create_pipeline %d failed", i);
#endif
            ret = -1;
            break;
        }

#if NCNN_CUDA
        if (cmd_upload_cuda && layer->support_cuda)
        {
            ret = layer->upload_model(*cmd_upload_cuda, get_masked_option(opt_upload_cuda, layer));
            if (ret != 0)
            {
                NCNN_LOGE("CUDA weight upload failed at layer %d: %d", i, ret);
                break;
            }

            if (cmd_upload_cuda->pending_upload_total() > 256 * 1024 * 1024)
            {
                // reset 已等待本批上传完成，并保留传输流供下一批复用
                ret = cmd_upload_cuda->reset();
                if (ret != 0)
                    break;
            }
        }
#endif

#if NCNN_VULKAN
        if (layer->support_vulkan && opt.use_vulkan_compute && cmd_upload)
        {
            int uret = layer->upload_model(*cmd_upload, get_masked_option(opt_upload, layer));
            if (uret != 0)
            {
#if NCNN_STRING
                NCNN_LOGE("layer upload_model %d %s failed", i, layer->name.c_str());
#else
                NCNN_LOGE("layer upload_model %d failed", i);
#endif
                ret = -1;
                break;
            }

            // commit as soon as we collect 256M pending
            if (cmd_upload->pending_upload_total() > 256 * 1024 * 1024)
            {
                uret = cmd_upload->submit_and_wait();
                if (uret != 0)
                {
                    ret = -1;
                    break;
                }

                cmd_upload->reset();
            }
        }
#endif // NCNN_VULKAN
    }

    if (opt.use_local_pool_allocator)
    {
        if (opt.blob_allocator == 0)
        {
            if (!d->local_blob_allocator)
            {
                d->local_blob_allocator = new PoolAllocator;
                d->local_blob_allocator->set_size_compare_ratio(0.f);
            }
        }
        if (opt.workspace_allocator == 0)
        {
            if (!d->local_workspace_allocator)
            {
                d->local_workspace_allocator = new PoolAllocator;
                d->local_workspace_allocator->set_size_compare_ratio(0.f);
            }
        }
    }

#if NCNN_CUDA
    if (ret == 0 && opt.use_cuda && cmd_upload_cuda)
        ret = cmd_upload_cuda->submit_and_wait();
    if (ret == 0 && opt.use_cuda)
        d->cuda_batches = std::make_shared<CudaBatchCache>();
#endif

#if NCNN_VULKAN
    if (ret == 0 && opt.use_vulkan_compute && cmd_upload)
    {
        ret = cmd_upload->submit_and_wait();
        if (ret == 0)
            ret = d->weight_vkallocator->finalize_weights();
    }

    if (cmd_upload)
    {
        delete cmd_upload;
    }
#endif // NCNN_VULKAN

    return ret;
}

#if NCNN_STDIO
#if NCNN_STRING
int Net::load_param(FILE* fp)
{
    DataReaderFromStdio dr(fp);
    return load_param(dr);
}

int Net::load_param_mem(const char* _mem)
{
    const unsigned char* mem = (const unsigned char*)_mem;
    DataReaderFromMemory dr(mem);
    return load_param(dr);
}

int Net::load_param(const char* protopath)
{
    FILE* fp = fopen(protopath, "rb");
    if (!fp)
    {
        NCNN_LOGE("fopen %s failed", protopath);
        return -1;
    }

    int ret = load_param(fp);
    fclose(fp);
    return ret;
}

#if _WIN32
int Net::load_param(const wchar_t* protopath)
{
    FILE* fp = _wfopen(protopath, L"rb");
    if (!fp)
    {
        NCNN_LOGE("_wfopen %ls failed", protopath);
        return -1;
    }

    int ret = load_param(fp);
    fclose(fp);
    return ret;
}
#endif
#endif // NCNN_STRING

int Net::load_param_bin(FILE* fp)
{
    DataReaderFromStdio dr(fp);
    return load_param_bin(dr);
}

int Net::load_param_bin(const char* protopath)
{
    FILE* fp = fopen(protopath, "rb");
    if (!fp)
    {
        NCNN_LOGE("fopen %s failed", protopath);
        return -1;
    }

    int ret = load_param_bin(fp);
    fclose(fp);
    return ret;
}

#if _WIN32
int Net::load_param_bin(const wchar_t* protopath)
{
    FILE* fp = _wfopen(protopath, L"rb");
    if (!fp)
    {
        NCNN_LOGE("_wfopen %ls failed", protopath);
        return -1;
    }

    int ret = load_param_bin(fp);
    fclose(fp);
    return ret;
}
#endif

int Net::load_model(FILE* fp)
{
    DataReaderFromStdio dr(fp);
    return load_model(dr);
}

int Net::load_model(const char* modelpath)
{
#if defined _WIN32 || __ANDROID__ || defined __OHOS__ || defined __linux__ || __APPLE__
    if (opt.use_mapped_model_loading)
    {
        int ret = d->mapped_model_file.open(modelpath);
        if (ret == 0)
        {
            const unsigned char* ptr = (const unsigned char*)d->mapped_model_file.mapped_ptr();
            const unsigned char* mem = ptr;
            const size_t size = d->mapped_model_file.size();
            DataReaderFromMemory dr(mem, size);
            ret = load_model(dr);
            if (ret != 0)
            {
                d->mapped_model_file.close();
                return -1;
            }

            const size_t consumed = (size_t)(mem - ptr);
            if (consumed != size)
            {
                NCNN_LOGE("mapped_file consumed %zu != %zu", consumed, size);
                d->mapped_model_file.close();
                return -1;
            }

            return 0;
        }

        // fallback to regular file loading
    }
#endif // defined _WIN32 || __ANDROID__ || defined __OHOS__ || defined __linux__ || __APPLE__

    FILE* fp = fopen(modelpath, "rb");
    if (!fp)
    {
        NCNN_LOGE("fopen %s failed", modelpath);
        return -1;
    }

    int ret = load_model(fp);
    fclose(fp);
    return ret;
}

#if _WIN32
int Net::load_model(const wchar_t* modelpath)
{
#if defined _WIN32 || __ANDROID__ || defined __OHOS__ || defined __linux__ || __APPLE__
    if (opt.use_mapped_model_loading)
    {
        int ret = d->mapped_model_file.open(modelpath);
        if (ret == 0)
        {
            const unsigned char* ptr = (const unsigned char*)d->mapped_model_file.mapped_ptr();
            const unsigned char* mem = ptr;
            const size_t size = d->mapped_model_file.size();
            DataReaderFromMemory dr(mem, size);
            ret = load_model(dr);
            if (ret != 0)
            {
                d->mapped_model_file.close();
                return -1;
            }

            const size_t consumed = (size_t)(mem - ptr);
            if (consumed != size)
            {
                NCNN_LOGE("mapped_file consumed %zu != %zu", consumed, size);
                d->mapped_model_file.close();
                return -1;
            }

            return 0;
        }

        // fallback to regular file loading
    }
#endif // defined _WIN32 || __ANDROID__ || defined __OHOS__ || defined __linux__ || __APPLE__

    FILE* fp = _wfopen(modelpath, L"rb");
    if (!fp)
    {
        NCNN_LOGE("_wfopen %ls failed", modelpath);
        return -1;
    }

    int ret = load_model(fp);
    fclose(fp);
    return ret;
}
#endif
#endif // NCNN_STDIO

size_t Net::load_param(const unsigned char* _mem)
{
    const unsigned char* mem = _mem;
    DataReaderFromMemory dr(mem);
    load_param_bin(dr);
    return (size_t)(mem - _mem);
}

size_t Net::load_model(const unsigned char* _mem)
{
    const unsigned char* mem = _mem;
    DataReaderFromMemory dr(mem);
    load_model(dr);
    return (size_t)(mem - _mem);
}

#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 9
#if NCNN_STRING
int Net::load_param(AAsset* asset)
{
    DataReaderFromAndroidAsset dr(asset);
    return load_param(dr);
}

int Net::load_param(AAssetManager* mgr, const char* assetpath)
{
    AAsset* asset = AAssetManager_open(mgr, assetpath, AASSET_MODE_BUFFER);
    if (!asset)
    {
        NCNN_LOGE("AAssetManager_open %s failed", assetpath);
        return -1;
    }

    int ret = load_param(asset);
    AAsset_close(asset);
    return ret;
}
#endif // NCNN_STRING

int Net::load_param_bin(AAsset* asset)
{
    DataReaderFromAndroidAsset dr(asset);
    return load_param_bin(dr);
}

int Net::load_param_bin(AAssetManager* mgr, const char* assetpath)
{
    AAsset* asset = AAssetManager_open(mgr, assetpath, AASSET_MODE_BUFFER);
    if (!asset)
    {
        NCNN_LOGE("AAssetManager_open %s failed", assetpath);
        return -1;
    }

    int ret = load_param_bin(asset);
    AAsset_close(asset);
    return ret;
}

int Net::load_model(AAsset* asset)
{
    DataReaderFromAndroidAsset dr(asset);
    return load_model(dr);
}

int Net::load_model(AAssetManager* mgr, const char* assetpath)
{
    AAsset* asset = AAssetManager_open(mgr, assetpath, AASSET_MODE_STREAMING);
    if (!asset)
    {
        NCNN_LOGE("AAssetManager_open %s failed", assetpath);
        return -1;
    }

    int ret = load_model(asset);
    AAsset_close(asset);
    return ret;
}
#endif // __ANDROID_API__ >= 9
#endif // NCNN_PLATFORM_API

int NetPrivate::find_overwrite_builtin_layer_index(int typeindex) const
{
    for (size_t i = 0; i < overwrite_builtin_layer_registry.size(); i++)
    {
        if (overwrite_builtin_layer_registry[i].typeindex == typeindex)
            return static_cast<int>(i);
    }

    return -1;
}

void NetPrivate::destroy_layer(Layer* layer)
{
    if (layer->typeindex & ncnn::LayerType::CustomBit)
    {
        int custom_index = layer->typeindex & ~ncnn::LayerType::CustomBit;
        if (custom_layer_registry[custom_index].destroyer)
        {
            custom_layer_registry[custom_index].destroyer(layer, custom_layer_registry[custom_index].userdata);
        }
        else
        {
            delete layer;
        }
    }
    else
    {
        // check overwrite builtin layer destroyer
        int index = find_overwrite_builtin_layer_index(layer->typeindex);

        if (index != -1 && overwrite_builtin_layer_registry[index].destroyer)
        {
            overwrite_builtin_layer_registry[index].destroyer(layer, overwrite_builtin_layer_registry[index].userdata);
        }
        else
        {
            delete layer;
        }
    }
}

void NetPrivate::clear_layers()
{
    blobs.clear();
    for (size_t i = 0; i < layers.size(); i++)
    {
        Layer* layer = layers[i];

        if (!layer)
            continue;

        destroy_layer(layer);
    }
    layers.clear();
    input_blob_indexes.clear();
    output_blob_indexes.clear();
#if NCNN_STRING
    input_blob_names.clear();
    output_blob_names.clear();
#endif // NCNN_STRING
}

void Net::clear()
{
#if NCNN_CUDA
    d->cuda_batches.reset();
#endif

    for (size_t i = 0; i < d->layers.size(); i++)
    {
        Layer* layer = d->layers[i];

        if (!layer)
            continue;

        Option opt1 = get_masked_option(opt, layer);
        int dret = layer->destroy_pipeline(opt1);
        if (dret != 0)
        {
            NCNN_LOGE("layer destroy_pipeline failed");
            // ignore anyway
        }
    }

    d->clear_layers();

    if (d->local_blob_allocator)
    {
        delete d->local_blob_allocator;
        d->local_blob_allocator = 0;
    }
    if (d->local_workspace_allocator)
    {
        delete d->local_workspace_allocator;
        d->local_workspace_allocator = 0;
    }

#if NCNN_VULKAN
    if (d->weight_vkallocator)
    {
        delete d->weight_vkallocator;
        d->weight_vkallocator = 0;
    }
    if (d->weight_staging_vkallocator)
    {
        delete d->weight_staging_vkallocator;
        d->weight_staging_vkallocator = 0;
    }
    if (d->pipeline_cache)
    {
        delete d->pipeline_cache;
        d->pipeline_cache = 0;
        opt.pipeline_cache = 0;
    }
#endif // NCNN_VULKAN
}

Extractor Net::create_extractor() const
{
    return Extractor(this, d->blobs.size());
}

const std::vector<int>& Net::input_indexes() const
{
    return d->input_blob_indexes;
}

const std::vector<int>& Net::output_indexes() const
{
    return d->output_blob_indexes;
}

#if NCNN_STRING
const std::vector<const char*>& Net::input_names() const
{
    return d->input_blob_names;
}

const std::vector<const char*>& Net::output_names() const
{
    return d->output_blob_names;
}
#endif

const std::vector<Blob>& Net::blobs() const
{
    return d->blobs;
}

const std::vector<Layer*>& Net::layers() const
{
    return d->layers;
}

std::vector<Blob>& Net::mutable_blobs()
{
#if NCNN_CUDA
    if (d->cuda_batches)
        d->cuda_batches = std::make_shared<CudaBatchCache>();
#endif
    return d->blobs;
}

std::vector<Layer*>& Net::mutable_layers()
{
#if NCNN_CUDA
    if (d->cuda_batches)
        d->cuda_batches = std::make_shared<CudaBatchCache>();
#endif
    return d->layers;
}

#if NCNN_CUDA
void Net::set_cuda_device(int device_index)
{
    const CudaDevice* cudadev = get_gpu_device_cuda(device_index);
    if (!cudadev)
    {
        NCNN_LOGE("CUDA device %d unavailable", device_index);
        return;
    }

    set_cuda_device(cudadev);
}

void Net::set_cuda_device(const CudaDevice* _cudadev)
{
    if (!d->layers.empty())
    {
        NCNN_LOGE("set_cuda_device must be called before loading the network");
        return;
    }

    if (_cudadev && !_cudadev->is_valid())
    {
        NCNN_LOGE("invalid CUDA device");
        return;
    }

    opt.cuda_device_index = _cudadev ? _cudadev->info.device_index() : -1;
    d->cudadev = _cudadev;
    d->cuda_extra_devices.clear();
}

int Net::set_cuda_devices(const std::vector<int>& device_indexes)
{
    if (!d->layers.empty())
    {
        NCNN_LOGE("set_cuda_devices must be called before loading the network");
        return -1;
    }

    if (device_indexes.empty())
    {
        NCNN_LOGE("empty CUDA device list");
        return -1;
    }

    const int device_count = get_gpu_count_cuda();
    std::vector<unsigned char> selected(device_count, 0);
    std::vector<const CudaDevice*> extra_devices;
    extra_devices.reserve(device_indexes.size() - 1);
    const CudaDevice* primary = 0;
    for (int device_index : device_indexes)
    {
        if (device_index < 0 || device_index >= device_count || selected[device_index])
        {
            NCNN_LOGE("invalid or duplicate CUDA device %d", device_index);
            return -1;
        }

        const CudaDevice* device = get_gpu_device_cuda(device_index);
        if (!device || !device->is_valid())
        {
            NCNN_LOGE("CUDA device %d unavailable", device_index);
            return -1;
        }

        selected[device_index] = 1;
        if (!primary)
            primary = device;
        else
            extra_devices.push_back(device);
    }

    opt.cuda_device_index = device_indexes.front();
    d->cudadev = primary;
    d->cuda_extra_devices.swap(extra_devices);
    return 0;
}

const CudaDevice* Net::cuda_device() const
{
    return d->cudadev;
}
#endif

#if NCNN_VULKAN
void Net::set_vulkan_device(int device_index)
{
    opt.vulkan_device_index = device_index;
    d->vkdev = get_gpu_device(device_index);
}

void Net::set_vulkan_device(const VulkanDevice* _vkdev)
{
    opt.vulkan_device_index = _vkdev->info.device_index();
    d->vkdev = _vkdev;
}

void Net::set_weight_file_directory(const char* path)
{
    d->weight_file_directory = path ? path : "";
}

#if _WIN32
void Net::set_weight_file_directory(const wchar_t* path)
{
    if (!path || !path[0])
    {
        d->weight_file_directory.clear();
        return;
    }
    int length = WideCharToMultiByte(CP_UTF8, 0, path, -1, 0, 0, 0, 0);
    if (length == 0)
    {
        NCNN_LOGE("convert weight file directory failed %lu", GetLastError());
        return;
    }
    std::vector<char> utf8(length);
    if (!WideCharToMultiByte(CP_UTF8, 0, path, -1, utf8.data(), length, 0, 0))
    {
        NCNN_LOGE("convert weight file directory failed %lu", GetLastError());
        return;
    }
    d->weight_file_directory = utf8.data();
}
#endif

const VulkanDevice* Net::vulkan_device() const
{
    return d->vkdev;
}
#endif // NCNN_VULKAN

#if NCNN_STRING
int Net::find_blob_index_by_name(const char* name) const
{
    for (size_t i = 0; i < d->blobs.size(); i++)
    {
        const Blob& blob = d->blobs[i];
        if (blob.name == name)
        {
            return static_cast<int>(i);
        }
    }

    NCNN_LOGE("find_blob_index_by_name %s failed", name);
    return -1;
}

int Net::find_layer_index_by_name(const char* name) const
{
    for (size_t i = 0; i < d->layers.size(); i++)
    {
        const Layer* layer = d->layers[i];
        if (layer->name == name)
        {
            return static_cast<int>(i);
        }
    }

    NCNN_LOGE("find_layer_index_by_name %s failed", name);
    return -1;
}

int Net::custom_layer_to_index(const char* type)
{
    const size_t custom_layer_registry_entry_count = d->custom_layer_registry.size();
    for (size_t i = 0; i < custom_layer_registry_entry_count; i++)
    {
        if (strcmp(type, d->custom_layer_registry[i].name) == 0)
            return static_cast<int>(i);
    }

    return -1;
}

Layer* Net::create_custom_layer(const char* type)
{
    int index = custom_layer_to_index(type);
    if (index == -1)
        return 0;

    return create_custom_layer(index);
}

Layer* Net::create_overwrite_builtin_layer(const char* type)
{
    int typeindex = layer_to_index(type);
    if (typeindex == -1)
        return 0;

    return create_overwrite_builtin_layer(typeindex);
}
#endif // NCNN_STRING

Layer* Net::create_custom_layer(int index)
{
    const size_t custom_layer_registry_entry_count = d->custom_layer_registry.size();
    if (index < 0 || static_cast<unsigned int>(index) >= custom_layer_registry_entry_count)
        return 0;

    layer_creator_func layer_creator = d->custom_layer_registry[index].creator;
    if (!layer_creator)
        return 0;

    Layer* layer = layer_creator(d->custom_layer_registry[index].userdata);
    if (!layer)
        return 0;

    layer->typeindex = ncnn::LayerType::CustomBit | index;
    return layer;
}

Layer* Net::create_overwrite_builtin_layer(int typeindex)
{
    int index = d->find_overwrite_builtin_layer_index(typeindex);

    if (index == -1)
        return 0;

    layer_creator_func layer_creator = d->overwrite_builtin_layer_registry[index].creator;
    if (!layer_creator)
        return 0;

    Layer* layer = layer_creator(d->overwrite_builtin_layer_registry[index].userdata);
    if (!layer)
        return 0;

    layer->typeindex = typeindex;
    return layer;
}

class ExtractorPrivate
{
public:
    ExtractorPrivate(const Net* _net)
        : net(_net)
    {
#if NCNN_VULKAN
        local_blob_vkallocator = 0;
        local_staging_vkallocator = 0;
#endif
    }
    const Net* net;
    std::vector<Mat> blob_mats;
    Option opt;

#if NCNN_CUDA
    std::vector<CudaMat> blob_mats_cuda;
    bool cuda_evaluated = false;

    void invalidate_cuda_outputs(int input)
    {
        if (!cuda_evaluated)
            return;

        // 重新绑定输入时只失效依赖它的结果。保留其他输入、独立分支和已交给用户的引用。
        const std::vector<Blob>& blobs = net->blobs();
        const std::vector<Layer*>& layers = net->layers();
        std::vector<unsigned char> visited(layers.size());
        std::vector<int> pending(1, input);
        while (!pending.empty())
        {
            const int index = blobs[pending.back()].consumer;
            pending.pop_back();
            if (index < 0 || index >= (int)layers.size() || visited[index])
                continue;
            visited[index] = 1;
            for (int top : layers[index]->tops)
            {
                blob_mats[top].release();
                blob_mats_cuda[top].release();
                pending.push_back(top);
            }
        }
    }
#endif

#if NCNN_VULKAN
    VkAllocator* local_blob_vkallocator;
    VkAllocator* local_staging_vkallocator;

    std::vector<VkMat> blob_mats_gpu;
#endif // NCNN_VULKAN
};

Extractor::Extractor(const Net* _net, size_t blob_count)
    : d(new ExtractorPrivate(_net))
{
    d->blob_mats.resize(blob_count);
    d->opt = d->net->opt;

#if NCNN_CUDA
    if (d->net->opt.use_cuda)
    {
        d->blob_mats_cuda.resize(blob_count);
    }
#endif

#if NCNN_VULKAN
    if (d->net->opt.use_vulkan_compute)
    {
        d->local_blob_vkallocator = 0;
        d->local_staging_vkallocator = 0;

        d->blob_mats_gpu.resize(blob_count);
    }
#endif // NCNN_VULKAN
}

Extractor::~Extractor()
{
    clear();

    delete d;
}

Extractor::Extractor(const Extractor& rhs)
    : d(new ExtractorPrivate(0))
{
    d->net = rhs.d->net;
    d->blob_mats = rhs.d->blob_mats;
    d->opt = rhs.d->opt;

#if NCNN_CUDA
    d->blob_mats_cuda = rhs.d->blob_mats_cuda;
    d->cuda_evaluated = rhs.d->cuda_evaluated;
#endif // NCNN_CUDA

#if NCNN_VULKAN
    d->local_blob_vkallocator = 0;
    d->local_staging_vkallocator = 0;

    d->blob_mats_gpu = rhs.d->blob_mats_gpu;
#endif // NCNN_VULKAN
}

Extractor& Extractor::operator=(const Extractor& rhs)
{
    if (this == &rhs)
        return *this;

    clear();

    d->net = rhs.d->net;
    d->blob_mats = rhs.d->blob_mats;
    d->opt = rhs.d->opt;

#if NCNN_CUDA
    d->blob_mats_cuda = rhs.d->blob_mats_cuda;
    d->cuda_evaluated = rhs.d->cuda_evaluated;
#endif // NCNN_CUDA

#if NCNN_VULKAN
    d->local_blob_vkallocator = 0;
    d->local_staging_vkallocator = 0;

    d->blob_mats_gpu = rhs.d->blob_mats_gpu;
#endif // NCNN_VULKAN

    return *this;
}

void Extractor::clear()
{
    d->blob_mats.clear();

#if NCNN_CUDA
    d->blob_mats_cuda.clear();
#endif // NCNN_CUDA

#if NCNN_VULKAN
    if (d->opt.use_vulkan_compute)
    {
        d->blob_mats_gpu.clear();

        if (d->local_blob_vkallocator)
        {
            d->net->vulkan_device()->reclaim_blob_allocator(d->local_blob_vkallocator);
            d->local_blob_vkallocator = 0;
        }
        if (d->local_staging_vkallocator)
        {
            d->net->vulkan_device()->reclaim_staging_allocator(d->local_staging_vkallocator);
            d->local_staging_vkallocator = 0;
        }
    }
#endif // NCNN_VULKAN
}

void Extractor::set_light_mode(bool enable)
{
    d->opt.lightmode = enable;
}

void Extractor::set_blob_allocator(Allocator* allocator)
{
    d->opt.blob_allocator = allocator;
}

void Extractor::set_workspace_allocator(Allocator* allocator)
{
    d->opt.workspace_allocator = allocator;
}

void Extractor::set_kvcache_allocator(Allocator* allocator)
{
    d->opt.kvcache_allocator = allocator;
}

void Extractor::set_kvcache_max_seqlen_hint(int max_seqlen_hint)
{
    d->opt.kvcache_max_seqlen_hint = max_seqlen_hint;
}

#if NCNN_VULKAN
void Extractor::set_blob_vkallocator(VkAllocator* allocator)
{
    d->opt.blob_vkallocator = allocator;
}

void Extractor::set_workspace_vkallocator(VkAllocator* allocator)
{
    d->opt.workspace_vkallocator = allocator;
}

void Extractor::set_staging_vkallocator(VkAllocator* allocator)
{
    d->opt.staging_vkallocator = allocator;
}

void Extractor::set_kvcache_vkallocator(VkAllocator* allocator)
{
    d->opt.kvcache_vkallocator = allocator;
}
#endif // NCNN_VULKAN

#if NCNN_CUDA
void Extractor::set_kvcache_cudaallocator(CudaAllocator* allocator)
{
    d->opt.kvcache_cudaallocator = allocator;
}
#endif // NCNN_CUDA

#if NCNN_STRING
int Extractor::input(const char* blob_name, const Mat& in)
{
    int blob_index = d->net->find_blob_index_by_name(blob_name);
    if (blob_index == -1)
    {
        NCNN_LOGE("Try");
        const std::vector<const char*>& input_names = d->net->input_names();
        for (size_t i = 0; i < input_names.size(); i++)
        {
            NCNN_LOGE("    ex.input(\"%s\", in%d);", input_names[i], (int)i);
        }

        return -1;
    }

    return input(blob_index, in);
}

int Extractor::extract(const char* blob_name, Mat& feat, int type)
{
    int blob_index = d->net->find_blob_index_by_name(blob_name);
    if (blob_index == -1)
    {
        NCNN_LOGE("Try");
        const std::vector<const char*>& output_names = d->net->output_names();
        for (size_t i = 0; i < output_names.size(); i++)
        {
            NCNN_LOGE("    ex.extract(\"%s\", out%d);", output_names[i], (int)i);
        }

        return -1;
    }

    return extract(blob_index, feat, type);
}
#endif // NCNN_STRING

int Extractor::input(int blob_index, const Mat& in)
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats.size())
        return -1;

    d->blob_mats[blob_index] = in;

#if NCNN_CUDA
    // 同一输入重新赋值后，另一端的旧副本不再有效
    if (blob_index < (int)d->blob_mats_cuda.size())
    {
        d->invalidate_cuda_outputs(blob_index);
        d->blob_mats_cuda[blob_index].release();
    }
#endif // NCNN_CUDA

    return 0;
}

int Extractor::extract(int blob_index, Mat& feat, int type)
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats.size())
        return -1;

    if (d->opt.kvcache_allocator && d->opt.kvcache_allocator == d->opt.blob_allocator)
    {
        NCNN_LOGE("kvcache_allocator must be different from blob_allocator");
        return -1;
    }

#if NCNN_BATCH
    if (d->opt.kvcache_allocator)
    {
        for (size_t i = 0; i < d->blob_mats.size(); i++)
        {
            if (d->blob_mats[i].n > 1)
            {
                NCNN_LOGE("kvcache does not support batch");
                return -1;
            }
        }
    }
#endif // NCNN_BATCH

    int old_blocktime = get_kmp_blocktime();
    set_kmp_blocktime(d->opt.openmp_blocktime);

    int old_flush_denormals = get_flush_denormals();
    set_flush_denormals(d->opt.flush_denormals);

    int ret = 0;

    // preserve kv cache storage layout and reserved capacity
    const int layer_index = d->net->blobs()[blob_index].producer;
    const Layer* layer = layer_index >= 0 && layer_index < (int)d->net->layers().size() ? d->net->layers()[layer_index] : 0;
    if (layer && (layer->typeindex == LayerType::MultiHeadAttention || layer->typeindex == LayerType::SDPA) && layer->tops.size() == 3 && blob_index != layer->tops[0])
        type = 1;

    bool need_extract = d->blob_mats[blob_index].dims == 0;
#if NCNN_CUDA
    // 同一输出切换原始精度和 FP32 时，按请求重新下载
    if (d->opt.use_cuda && !need_extract && d->blob_mats_cuda[blob_index].elemsize == 2u)
    {
        const int download_bits = type == 0 && (d->opt.use_bf16_storage || d->opt.use_fp16_storage) ? 32 : 16;
        need_extract = d->blob_mats[blob_index].elembits() != download_bits;
    }
#endif

    if (need_extract)
    {
        // use local allocator
        if (d->opt.use_local_pool_allocator)
        {
            if (!d->opt.blob_allocator)
            {
                d->opt.blob_allocator = d->net->d->local_blob_allocator;
            }
            if (!d->opt.workspace_allocator)
            {
                d->opt.workspace_allocator = d->net->d->local_workspace_allocator;
            }
        }

#if NCNN_CUDA
        if (d->opt.use_cuda)
        {
            ncnn::CudaCompute cmd(d->net->cuda_device());

            // 提取 Mat 时，CPU 层的输出直接留在主存
            ret = d->net->d->extract_cuda(d, blob_index, 0, cmd);

            if (ret == 0 && d->blob_mats_cuda[blob_index].dims != 0)
            {
                // 普通下载按 Option 转换，type=1 和 KV 缓存保留原始存储
                const CudaMat& feat_cuda = d->blob_mats_cuda[blob_index];
                // 输出独立于 Net 的局部池，避免返回前再复制整张 Mat。
                Option download_opt = d->opt;
                if (download_opt.blob_allocator == d->net->d->local_blob_allocator)
                    download_opt.blob_allocator = 0;
                Mat downloaded;
                if (type == 0)
                    cmd.record_download(feat_cuda, downloaded, download_opt);
                else
                    cmd.record_clone(feat_cuda, downloaded, download_opt);

                ret = cmd.submit_and_wait();
                if (ret == 0)
                    d->blob_mats[blob_index] = downloaded;
            }

            if (ret != 0)
            {
                set_kmp_blocktime(old_blocktime);
                set_flush_denormals(old_flush_denormals);
                return ret;
            }
        }
        else
#endif // NCNN_CUDA
#if NCNN_VULKAN
        if (d->opt.use_vulkan_compute)
        {
            // use local allocator
            if (!d->opt.blob_vkallocator)
            {
                d->local_blob_vkallocator = d->net->vulkan_device()->acquire_blob_allocator();
                d->opt.blob_vkallocator = d->local_blob_vkallocator;
            }
            if (!d->opt.workspace_vkallocator)
            {
                d->opt.workspace_vkallocator = d->opt.blob_vkallocator;
            }
            if (!d->opt.staging_vkallocator)
            {
                d->local_staging_vkallocator = d->net->vulkan_device()->acquire_staging_allocator();
                d->opt.staging_vkallocator = d->local_staging_vkallocator;
            }

            ncnn::VkCompute cmd(d->net->vulkan_device());
#if NCNN_BENCHMARK
            cmd.create_query_pool(d->net->layers().size() * 2);
#endif // NCNN_BENCHMARK

            VkMat feat_gpu;
            ret = extract(blob_index, feat_gpu, cmd);

            if (ret == 0 && d->blob_mats[blob_index].dims == 0 && feat_gpu.dims != 0)
            {
                cmd.record_download(feat_gpu, d->blob_mats[blob_index], d->opt);

                ret = cmd.submit_and_wait();

#if NCNN_BENCHMARK
                std::vector<uint64_t> results(d->net->layers().size() * 2);
                cmd.get_query_pool_results(0, d->net->layers().size() * 2, results);
                for (size_t i = 0; i < d->net->layers().size(); i++)
                {
                    uint64_t start = results[i * 2];
                    uint64_t end = results[i * 2 + 1];
                    if (start == 0 || end == 0)
                        continue;

                    double duration_us = (end - start) * d->net->vulkan_device()->info.timestamp_period() / 1000;
                    NCNN_LOGE("%-24s %-30s %8.2lfus    |", d->net->layers()[i]->type.c_str(), d->net->layers()[i]->name.c_str(), duration_us);
                }
#endif // NCNN_BENCHMARK
            }
        }
        else
        {
            ret = d->net->d->forward_layer(layer_index, d->blob_mats, d->opt);
        }
#else
        ret = d->net->d->forward_layer(layer_index, d->blob_mats, d->opt);
#endif // NCNN_VULKAN
    }

    feat = d->blob_mats[blob_index];

    // empty is valid for outputs
    if (!feat.empty())
    {
        // preserve kv cache storage layout and reserved capacity
        const int producer = d->net->blobs()[blob_index].producer;
        const Layer* layer = producer >= 0 && producer < (int)d->net->layers().size() ? d->net->layers()[producer] : 0;
        if (layer && is_kvcache_layer(layer) && blob_index != layer->tops[0])
            type = 1;

        if (d->opt.use_packing_layout && (type == 0) && feat.elempack != 1)
        {
            Mat feat_unpacked;
            convert_packing(feat, feat_unpacked, 1, d->opt);
            feat = feat_unpacked;
            if (feat.empty())
                return -100;
        }

        // clang-format off
        // *INDENT-OFF*
#if (__ARM_FEATURE_MVE & 2)
        if (d->opt.use_fp16_storage && (type == 0))
        {
            if (feat.elembits() == 16)
            {
                Mat feat_fp32;
                cast_float16_to_float32(feat, feat_fp32, d->opt);
                feat = feat_fp32;
            }
        }
        else
#endif // (__ARM_FEATURE_MVE & 2)
#if NCNN_ARM82
        if (d->opt.use_fp16_storage && cpu_support_arm_asimdhp() && (type == 0))
        {
            if (feat.elembits() == 16)
            {
                Mat feat_fp32;
                cast_float16_to_float32(feat, feat_fp32, d->opt);
                feat = feat_fp32;
            }
        }
        else
#endif // NCNN_ARM82
#if NCNN_VFPV4
        if (d->opt.use_fp16_storage && !d->opt.use_bf16_storage && cpu_support_arm_vfpv4() && (type == 0))
        {
            if (feat.elembits() == 16)
            {
                Mat feat_fp32;
                cast_float16_to_float32(feat, feat_fp32, d->opt);
                feat = feat_fp32;
            }
        }
        else
#endif // NCNN_VFPV4
#if NCNN_ZFH
        if (d->opt.use_fp16_storage && (cpu_support_riscv_zvfh() || (!cpu_support_riscv_v() && cpu_support_riscv_zfh())) && (type == 0))
        {
            if (feat.elembits() == 16)
            {
                Mat feat_fp32;
                cast_float16_to_float32(feat, feat_fp32, d->opt);
                feat = feat_fp32;
            }
        }
        else
#endif // NCNN_ZFH
#if NCNN_BF16
        if (d->opt.use_bf16_storage && (type == 0))
        {
            if (feat.elembits() == 16)
            {
                Mat feat_fp32;
                cast_bfloat16_to_float32(feat, feat_fp32, d->opt);
                feat = feat_fp32;
            }
        }
        else
#endif // NCNN_BF16
        if (feat.elembits() == 8 && (type == 0))
        {
            Mat feat_fp32;
            cast_int8_to_float32(feat, feat_fp32, d->opt);
            feat = feat_fp32;
        }
        // *INDENT-ON*
        // clang-format on
        if (feat.empty())
            return -100;

        if (d->opt.use_local_pool_allocator && d->net->d->local_blob_allocator && feat.allocator == d->net->d->local_blob_allocator)
        {
            // detach the returned mat from local pool allocator
            // so we could destroy net instance much earlier
            feat = feat.clone();
            if (feat.empty())
                return -100;
        }
    }

    set_kmp_blocktime(old_blocktime);
    set_flush_denormals(old_flush_denormals);

    return ret;
}

#if NCNN_CUDA
int Extractor::input(const char* blob_name, const CudaMat& input_blob)
{
    int blob_index = d->net->find_blob_index_by_name(blob_name);
    if (blob_index == -1)
    {
        NCNN_LOGE("Try");
        const std::vector<const char*>& input_names = d->net->input_names();
        for (size_t i = 0; i < input_names.size(); i++)
        {
            NCNN_LOGE("    ex.input(\"%s\", in%d);", input_names[i], static_cast<int>(i));
        }

        return -1;
    }

    return input(blob_index, input_blob);
}

int Extractor::input(int blob_index, const CudaMat& input_blob)
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats_cuda.size())
        return -1;

    d->blob_mats_cuda[blob_index] = input_blob;
    d->invalidate_cuda_outputs(blob_index);
    d->blob_mats[blob_index].release();
    return 0;
}

int Extractor::extract(const char* blob_name, CudaMat& feat, CudaCompute& cmd)
{
    int blob_index = d->net->find_blob_index_by_name(blob_name);
    if (blob_index == -1)
    {
        NCNN_LOGE("Try");
        const std::vector<const char*>& output_names = d->net->output_names();
        for (size_t i = 0; i < output_names.size(); i++)
        {
            NCNN_LOGE("    ex.extract(\"%s\", out%d, cmd);", output_names[i], (int)i);
        }

        return -1;
    }

    return extract(blob_index, feat, cmd);
}

int Extractor::extract(int blob_index, CudaMat& feat, CudaCompute& cmd)
{
    return d->net->d->extract_cuda(d, blob_index, &feat, cmd);
}

int NetPrivate::extract_cuda(ExtractorPrivate* d, int blob_index, CudaMat* feat, CudaCompute& cmd) const
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats_cuda.size())
        return -1;

    ScopedCudaDevice device_scope;
    if (device_scope.select(cudadev) != 0)
        return -1;

    CudaAllocator* stream_allocator = cmd.blob_allocator();
    if (!stream_allocator)
        return -1;

    // 分配器仅绑定本次推理，不把借用的流写回 Extractor 的长期配置
    const int device_index = cudadev->info.device_index();
    Option opt_forward = d->opt;
    opt_forward.cuda_device_index = device_index;
    if (!opt_forward.blob_cudaallocator || opt_forward.blob_cudaallocator == cudadev->blob_allocator())
        opt_forward.blob_cudaallocator = stream_allocator;
    if (!opt_forward.workspace_cudaallocator || opt_forward.workspace_cudaallocator == cudadev->blob_allocator())
        opt_forward.workspace_cudaallocator = opt_forward.blob_cudaallocator;

    // 自定义分配器也必须属于当前设备，跨卡输入另走按需授权
    const CudaAllocator* allocators[] = {stream_allocator, opt_forward.blob_cudaallocator, opt_forward.workspace_cudaallocator, opt_forward.kvcache_cudaallocator};
    for (const CudaAllocator* allocator : allocators)
    {
        if (!allocator)
            continue;

        if (!allocator->cudadev || allocator->cudadev->info.device_index() != device_index)
        {
            NCNN_LOGE("CUDA allocator does not belong to device %d", device_index);
            return -1;
        }

        if (allocator != stream_allocator && allocator->type != CudaAllocator::Custom)
        {
            NCNN_LOGE("CUDA inference requires the command's blob allocator or a custom allocator");
            return -1;
        }
    }

    if (d->opt.kvcache_cudaallocator && (d->opt.kvcache_cudaallocator == opt_forward.blob_cudaallocator || d->opt.kvcache_cudaallocator == d->opt.blob_cudaallocator))
    {
        NCNN_LOGE("kvcache_cudaallocator must be different from blob_cudaallocator");
        return -1;
    }

#if NCNN_BATCH
    if (opt_forward.kvcache_cudaallocator)
    {
        for (size_t i = 0; i < d->blob_mats.size(); i++)
        {
            if (d->blob_mats[i].n > 1)
            {
                NCNN_LOGE("kvcache does not support batch");
                return -1;
            }
        }
    }
#endif // NCNN_BATCH

    int old_blocktime = get_kmp_blocktime();
    set_kmp_blocktime(d->opt.openmp_blocktime);

    int old_flush_denormals = get_flush_denormals();
    set_flush_denormals(d->opt.flush_denormals);

    int ret = 0;

    const Mat& host = d->blob_mats[blob_index];
    CudaMat& device = d->blob_mats_cuda[blob_index];
    d->cuda_evaluated = true;
    const bool cuda_cached = device.dims != 0;
    if (!cuda_cached && host.dims == 0)
        ret = forward_cuda_batches(blobs[blob_index].producer, feat ? blob_index : -1, d->blob_mats, d->blob_mats_cuda, cmd, opt_forward);

    // 已缓存的设备结果可能来自其他流或其他卡。CPU 结果仅在请求 CudaMat 时上传。
    if (ret == 0 && (cuda_cached || (feat && !host.empty())))
        ret = prepare_cuda_blob(host, device, cmd, opt_forward);

    if (ret == 0 && feat && cuda_cached)
        ret = cmd.wait_for(device);

    if (feat)
    {
        if (ret == 0)
            *feat = device;
        else
            feat->release();
    }

    set_kmp_blocktime(old_blocktime);
    set_flush_denormals(old_flush_denormals);

    return ret;
}
#endif // NCNN_CUDA

#if NCNN_VULKAN
#if NCNN_STRING
int Extractor::input(const char* blob_name, const VkMat& in)
{
    int blob_index = d->net->find_blob_index_by_name(blob_name);
    if (blob_index == -1)
    {
        NCNN_LOGE("Try");
        const std::vector<const char*>& input_names = d->net->input_names();
        for (size_t i = 0; i < input_names.size(); i++)
        {
            NCNN_LOGE("    ex.input(\"%s\", in%d);", input_names[i], (int)i);
        }

        return -1;
    }

    return input(blob_index, in);
}

int Extractor::extract(const char* blob_name, VkMat& feat, VkCompute& cmd)
{
    int blob_index = d->net->find_blob_index_by_name(blob_name);
    if (blob_index == -1)
    {
        NCNN_LOGE("Try");
        const std::vector<const char*>& output_names = d->net->output_names();
        for (size_t i = 0; i < output_names.size(); i++)
        {
            NCNN_LOGE("    ex.extract(\"%s\", out%d);", output_names[i], (int)i);
        }

        return -1;
    }

    return extract(blob_index, feat, cmd);
}
#endif // NCNN_STRING

int Extractor::input(int blob_index, const VkMat& in)
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats.size())
        return -1;

    d->blob_mats_gpu[blob_index] = in;

    return 0;
}

int Extractor::extract(int blob_index, VkMat& feat, VkCompute& cmd)
{
    if (blob_index < 0 || blob_index >= (int)d->blob_mats.size())
        return -1;

    if (d->opt.kvcache_vkallocator && d->opt.kvcache_vkallocator == d->opt.blob_vkallocator)
    {
        NCNN_LOGE("kvcache_vkallocator must be different from blob_vkallocator");
        return -1;
    }

#if NCNN_BATCH
    if (d->opt.kvcache_vkallocator)
    {
        for (size_t i = 0; i < d->blob_mats.size(); i++)
        {
            if (d->blob_mats[i].n > 1)
            {
                NCNN_LOGE("kvcache does not support batch");
                return -1;
            }
        }
        for (size_t i = 0; i < d->blob_mats_gpu.size(); i++)
        {
            if (d->blob_mats_gpu[i].n > 1)
            {
                NCNN_LOGE("kvcache does not support batch");
                return -1;
            }
        }
    }
#endif // NCNN_BATCH

    int old_blocktime = get_kmp_blocktime();
    set_kmp_blocktime(d->opt.openmp_blocktime);

    int old_flush_denormals = get_flush_denormals();
    set_flush_denormals(d->opt.flush_denormals);

    int ret = 0;

    if (d->blob_mats_gpu[blob_index].dims == 0)
    {
        if (d->blob_mats[blob_index].dims != 0)
        {
            // host to buffer
            cmd.record_upload(d->blob_mats[blob_index], d->blob_mats_gpu[blob_index], d->opt);
        }
        else
        {
            int layer_index = d->net->blobs()[blob_index].producer;
            ret = d->net->d->forward_layer(layer_index, d->blob_mats, d->blob_mats_gpu, cmd, d->opt);
        }
    }

    feat = d->blob_mats_gpu[blob_index];

    set_kmp_blocktime(old_blocktime);
    set_flush_denormals(old_flush_denormals);

    return ret;
}
#endif // NCNN_VULKAN

} // namespace ncnn
