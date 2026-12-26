// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#ifndef NCNN_COMMAND_H
#define NCNN_COMMAND_H

#include "platform.h"

#if NCNN_CUDA

#include "mat.h"

namespace ncnn {

    class CudaComputePrivate;
    class NCNN_EXPORT CudaCompute
    {
    public:
        // 绑定指定的 CUDA 设备，按需初始化计算资源
        explicit CudaCompute(const CudaDevice* cudadev);

        // 等待未完成的任务，释放临时资源并归还计算流
        virtual ~CudaCompute();

    public:
        // 将 CPU 张量异步上传到 GPU，按需进行精度和数据布局转换
        void record_upload(const Mat& src, CudaMat& dst, const Option& opt);

        // 将 GPU 张量异步下载到 CPU，同步完成后才能读取结果
        void record_download(const CudaMat& src, Mat& dst, const Option& opt);

        // CPU 到 GPU 的异步深拷贝，保持原始数据精度
        void record_clone(const Mat& src, CudaMat& dst, const Option& opt);

        // GPU 到 CPU 的异步深拷贝，保持原始数据精度
        void record_clone(const CudaMat& src, Mat& dst, const Option& opt);

        // GPU 到 GPU 的异步深拷贝，保持原始数据精度
        void record_clone(const CudaMat& src, CudaMat& dst, const Option& opt);

        // 等待当前计算流中的所有任务完成，处理下载结果并释放临时资源
        int submit_and_wait();

        // 等待未完成的任务，重置命令状态并保留计算流供后续复用
        int reset();

        // 获取当前命令绑定的 CUDA 计算流，供算子启动 Kernel 使用
        int get_stream(cudaStream_t& stream);

        // 获取与当前计算流绑定的显存分配器
        CudaAllocator* blob_allocator() const;

    protected:
        // 当前命令绑定的 CUDA 设备
        const CudaDevice* cudadev;

    private:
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

#if NCNN_BENCHMARK
    int create_query_pool(uint32_t query_count);

    int get_query_pool_results(uint32_t first_query, uint32_t query_count, std::vector<uint64_t>& results);
#endif // NCNN_BENCHMARK

protected:
    const VulkanDevice* vkdev;

    void barrier_readwrite(const VkMat& binding);
    void barrier_readwrite(const VkImageMat& binding);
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
