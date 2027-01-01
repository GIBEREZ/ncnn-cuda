// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_COMMAND_H
#define NCNN_COMMAND_H

#include "platform.h"

#if NCNN_CUDA

#include "mat.h"
#include <functional>
#include <memory>

struct cublasContext;
struct cublasLtContext;
struct cudnnContext;

namespace ncnn {

    class CudaBlobAllocator;
    class CudaAccess;
    class CudaBatchCache;
    class CudaRecordedGraph;
    class CudaComputePrivate;
    class NCNN_EXPORT CudaCompute
    {
    public:
        // 绑定指定的 CUDA 设备，按需初始化计算资源
        explicit CudaCompute(const CudaDevice* cudadev);

        // 借用调用方创建的显式流及其分配器，两者须比命令和返回的 CudaMat 存活更久。
        explicit CudaCompute(CudaBlobAllocator& allocator);

        // 等待未完成的任务，释放临时资源并归还计算流
        virtual ~CudaCompute();

    public:
        // 将 CPU 张量异步上传到 GPU，按需进行精度和数据布局转换
        void record_upload(const Mat& src, CudaMat& dst, const Option& opt);

        // 复用本流已有的目标显存，形状和存储精度必须一致。不会替换地址。
        // record_upload 对已绑定的图输入自动采用这条路径。
        int record_upload_into(const Mat& src, CudaMat& dst, const Option& opt);

        // 将 GPU 张量异步下载到 CPU，同步完成后才能读取结果
        void record_download(const CudaMat& src, Mat& dst, const Option& opt);

        // CPU 到 GPU 的异步深拷贝，保持原始数据精度
        void record_clone(const Mat& src, CudaMat& dst, const Option& opt);

        // GPU 到 CPU 的异步深拷贝，保持原始数据精度
        void record_clone(const CudaMat& src, Mat& dst, const Option& opt);

        // GPU 到 GPU 的异步深拷贝，保持原始数据精度
        void record_clone(const CudaMat& src, CudaMat& dst, const Option& opt);

        // 列出已分配的读写张量。跨流访问在回调前等待数据就绪，回调后通知原流可复用。
        // 回调在调用线程立即执行，设备工作保持异步。同一命令由一个线程提交。
        int submit(const CudaMat* const* blobs, size_t count, const std::function<int(cudaStream_t)>& enqueue);
        int submit(const CudaMat& blob, const std::function<int(cudaStream_t)>& enqueue);

        // 仅等待已提交的生产任务，不复制数据。后续跨流读写使用 submit 登记完成点。
        int wait_for(const CudaMat& blob);

        // 等待已记录的外部就绪事件。录图时仅用于固定的前置依赖（如预热权重），
        // 事件须保持有效且不能被重新记录，直到 record_graph 返回。
        int wait_for_event(cudaEvent_t ready);

        // 录制固定地址的设备计算段。列出全部预分配张量，录制期间不得分配、上传或回读。
        // 回调仅在录制时调用，不执行设备计算。重复运行用 replay_graph，reset 释放已录制的图。
        int record_graph(const CudaMat* const* bindings, size_t count, const std::function<int(cudaStream_t)>& record);
        // 为固定形状的网络预留一块显存。本流中间张量在最后一个引用释放后可复用其区域。
        // workspace_bytes 限制峰值用量，输出可在重放后正常跨流读取。模型和外部权重须保持有效。
        int record_graph(const CudaMat* const* bindings, size_t count, size_t workspace_bytes, const std::function<int(cudaStream_t)>& record);
        // True only while this command is recording a graph that retains this buffer.
        bool is_graph_binding(const CudaMat& blob) const;
        // 最近一次成功录制的工作区峰值字节数，包含对齐间隔和 cuBLAS 工作区。
        size_t graph_workspace_used() const;
        int replay_graph();

        // 非阻塞查询。仅在 complete 为 true 且返回成功时，主机下载结果可用。
        int query(bool& complete);

        // 等待当前计算流中的所有任务完成，处理下载结果并释放临时资源
        int submit_and_wait();

        // 等待未完成的任务，重置命令状态并保留计算流供后续复用
        int reset();

        // 获取当前命令绑定的 CUDA 计算流，供算子启动 Kernel 使用
        int get_stream(cudaStream_t& stream);

        // 只在本次前向中借用句柄，保持流、数学模式、指针模式和工作区不变。
        // math_mode 取 cuBLAS 的数学模式常量，默认值为 CUBLAS_DEFAULT_MATH。
        int get_cublas_handle(cublasContext*& handle, int math_mode = 0);
        int get_cublaslt_handle(cublasLtContext*& handle);
        // 借用本流的句柄。首次录图时无法创建则返回 1，调用方沿用原有实现。
        int get_cudnn_handle(cudnnContext*& handle);

        // 自动录图时在本轮捕获结束后初始化持久权重。返回 false 时由调用方立即处理。
        bool defer_initialization(const std::function<int()>& initialize);

        // 获取与当前计算流绑定的显存分配器
        CudaAllocator* blob_allocator() const;

    protected:
        // 当前命令绑定的 CUDA 设备
        const CudaDevice* cudadev;

    private:
        friend class CudaMat;
        friend class NetPrivate;
        friend class CudaBatchPlan;
        friend class CudaRecordedGraph;
        friend class CudaCaptureScope;

        // 自动图由网络计划持有，与当前命令的手动图相互独立。
        struct Batch
        {
            Batch();
            ~Batch();

            std::unique_ptr<CudaRecordedGraph> graph;
            std::vector<unsigned char> modified;
            size_t required;
            std::vector<std::function<int()> > initializers;
        };

        // 这些状态只在图尚未提交时返回。
        enum { BatchDirect = 1, BatchRetry = 2, BatchEmpty = 3 };
        bool can_batch() const;
        std::shared_ptr<CudaBatchCache>* borrowed_batch_cache() const;
        bool writable(const CudaMat& blob) const;
        int prepare_cublas(bool standard, bool pedantic, bool gemm);
        int record_clone_into(const CudaMat& src, CudaMat& dst, const Option& opt);
        int record_batch(Batch& batch, std::vector<CudaMat>& inputs, size_t& capacity, const std::function<int(cudaStream_t)>& forward);
        int replay_batch(const Batch& batch);
        int record_graph_impl(const CudaMat* const* bindings, size_t count, size_t workspace_bytes, const std::function<int(cudaStream_t)>& record, Batch* batch);

        static bool allocate_graph_buffer(CudaMat& blob);
        static int init_access(CudaMat& blob);
        static void release_access(const CudaMat& blob);

        // 禁止复制构造，避免重复管理计算流及临时资源
        CudaCompute(const CudaCompute&) = delete;

        // 禁止复制赋值
        CudaCompute& operator=(const CudaCompute&) = delete;

        // 管理计算流、异步传输资源、临时内存及执行状态
        CudaComputePrivate* const d;
    };

    class CudaTransferPrivate;
    class NCNN_EXPORT CudaTransfer
    {
    public:
        explicit CudaTransfer(const CudaDevice* cudadev);
        virtual ~CudaTransfer();

    public:
        void record_upload(const Mat& src, CudaMat& dst, const Option& opt, bool flatten = true);

        // 查询权重传输，已完成时回收本批暂存区。
        int query(bool& complete);
        int submit_and_wait();

        int reset();

        uint64_t pending_upload_total() const;

    protected:
        const CudaDevice* cudadev;

    private:
        CudaTransfer(const CudaTransfer&) = delete;
        CudaTransfer& operator=(const CudaTransfer&) = delete;

        CudaTransferPrivate* const d;
    };

}

#endif

#if NCNN_VULKAN

#include "mat.h"

namespace ncnn {

class Pipeline;
#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
class ImportAndroidHardwareBufferPipeline;
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API
class VkComputePrivate;
class NCNN_EXPORT VkCompute
{
public:
    explicit VkCompute(const VulkanDevice* vkdev);
    virtual ~VkCompute();

public:
    void record_upload(const Mat& src, VkMat& dst, const Option& opt);

    void record_download(const VkMat& src, Mat& dst, const Option& opt);

    void record_clone(const Mat& src, VkMat& dst, const Option& opt);

    void record_clone(const Mat& src, VkImageMat& dst, const Option& opt);

    void record_clone(const VkMat& src, Mat& dst, const Option& opt);

    void record_clone(const VkImageMat& src, Mat& dst, const Option& opt);

    void record_clone(const VkMat& src, VkMat& dst, const Option& opt);

    void record_clone(const VkImageMat& src, VkImageMat& dst, const Option& opt);

    void record_clone(const VkMat& src, VkImageMat& dst, const Option& opt);

    void record_clone(const VkImageMat& src, VkMat& dst, const Option& opt);

    void record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& bindings, const std::vector<vk_constant_type>& constants, const VkMat& dispatcher);

    void record_pipeline(const Pipeline* pipeline, const std::vector<VkImageMat>& bindings, const std::vector<vk_constant_type>& constants, const VkImageMat& dispatcher);

    void record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const VkMat& dispatcher);
    void record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const VkImageMat& dispatcher);
    void record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const Mat& dispatcher);

#if NCNN_BENCHMARK
    void record_write_timestamp(uint32_t query);
#endif // NCNN_BENCHMARK

#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
    void record_import_android_hardware_buffer(const ImportAndroidHardwareBufferPipeline* pipeline, const VkImageMat& src, const VkMat& dst);
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API

    int submit_and_wait();

    int reset();

    uint64_t pending_dispatch_total() const;

    void set_command_reorder(bool enabled);
    bool command_reorder_enabled() const;

#if NCNN_BENCHMARK
    int create_query_pool(uint32_t query_count);

    int get_query_pool_results(uint32_t first_query, uint32_t query_count, std::vector<uint64_t>& results);
#endif // NCNN_BENCHMARK

protected:
    const VulkanDevice* vkdev;

    void barrier_readwrite(const VkMat& binding);
    void barrier_readwrite(const VkImageMat& binding);
    void barrier_readonly(const VkMat& binding);
    void barrier_readonly(const VkImageMat& binding);

private:
    VkComputePrivate* const d;
};

class VkTransferPrivate;
class NCNN_EXPORT VkTransfer
{
public:
    explicit VkTransfer(const VulkanDevice* vkdev);
    virtual ~VkTransfer();

public:
    void record_upload(const Mat& src, VkMat& dst, const Option& opt, bool flatten = true);

    int submit_and_wait();

    int reset();

    uint64_t pending_upload_total() const;

protected:
    const VulkanDevice* vkdev;

private:
    VkTransferPrivate* const d;
};

} // namespace ncnn

#endif // NCNN_VULKAN

#endif // NCNN_COMMAND_H
