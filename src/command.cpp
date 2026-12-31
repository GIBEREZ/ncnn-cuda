// Copyright 2020 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "command.h"

#if NCNN_CUDA

#include "gpu.h"

#include <cublas_v2.h>

#include <algorithm>
#include <atomic>
#include <limits.h>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_set>

namespace ncnn {

    // 按通道复制有效数据，跳过源和目标各自的对齐填充。步长和宽度均以字节为单位。
    static void copy_cuda_host_channels(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width, int channels)
    {
        if (channels == 1 || (src_pitch == width && dst_pitch == width))
        {
            memcpy(dst, src, width * channels);
            return;
        }

        for (int q = 0; q < channels; q++)
            memcpy((unsigned char*)dst + q * dst_pitch, (const unsigned char*)src + q * src_pitch, width);
    }

    static int copy_cuda_channels_async(void* dst, size_t dst_pitch, const void* src, size_t src_pitch,
                                        size_t width, int channels, cudaMemcpyKind kind, cudaStream_t stream)
    {
        cudaError_t ret;
        if (channels == 1 || (src_pitch == width && dst_pitch == width))
            ret = cudaMemcpyAsync(dst, src, width * channels, kind, stream);
        else
            ret = cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, channels, kind, stream);

        if (ret != cudaSuccess)
        {
            NCNN_LOGE("CUDA async copy failed (kind %d, %zu bytes x %d): %s", (int)kind, width, channels, cudaGetErrorString(ret));
            return ret == cudaErrorMemoryAllocation ? -100 : -1;
        }

        return 0;
    }

    // CudaMat 的元素总数使用 int，同时检查通道步长和字节数。
    template<typename T>
    static bool valid_cuda_copy_layout(const T& src)
    {
        if (src.dims < 1 || src.dims > 4 || src.w <= 0 || src.h <= 0 || src.d <= 0 || src.c <= 0 || !src.elemsize)
            return false;
        if ((src.dims < 4 && src.d != 1) || (src.dims < 3 && src.c != 1) || (src.dims == 1 && src.h != 1))
            return false;
        if ((size_t)src.w > (size_t)INT_MAX / src.h / src.d / src.c || src.cstep > (size_t)-1 / src.elemsize / src.c)
            return false;

        return src.cstep >= (size_t)src.w * src.h * src.d;
    }

    // 同一批池化权重共用上传流。模型加载通常会统一等待，无需逐块创建和记录事件。
    // 若计算命令提前读取，则在读端按需插入事件。归还上传流前断开本批的关联。
    class CudaWeightUpload
    {
    public:
        explicit CudaWeightUpload(cudaStream_t s) : stream(s) {}

        int wait_for(const CudaDevice* dev, cudaStream_t consumer)
        {
            MutexLockGuard guard(lock);
            return stream && stream != consumer ? dev->wait_cuda_peer_stream(dev, stream, consumer) : 0;
        }

        void complete()
        {
            MutexLockGuard guard(lock);
            stream = nullptr;
        }

    private:
        Mutex lock;
        cudaStream_t stream;
    };

    // 没有固定分配流的显存按存储跟踪完成事件，浅拷贝和 KV 缓存的不同长度视图共用。
    // 命令持有的是显存本身，不增加 CudaMat 的引用计数，以免影响原地计算判定。
    class CudaAccess
    {
    public:
        CudaAccess(const CudaMat& blob, int device)
            : allocator(blob.allocator), data(blob.gpu_data), device_index(device)
        {
        }

        void addref()
        {
            NCNN_XADD(&refs, 1);
        }

        void release()
        {
            if (NCNN_XADD(&refs, -1) == 1)
                delete this;
        }

        // 图可能先于输出被释放，按整块显存的生命周期计算常驻容量。
        void retain_workspace(const CudaDevice* dev, size_t bytes)
        {
            owner = dev;
            workspace_bytes = bytes;
            owner->adjust_graph_workspace(bytes, true);
        }

        // 调用者在同一把锁下完成等待、提交和记录。只比较上次的流，不向它提交新任务。
        int wait_for(const CudaDevice* dev, cudaStream_t stream)
        {
            if (failed || abandoned || device_index != dev->info.device_index())
            {
                NCNN_LOGE("CUDA buffer is unavailable or belongs to another device");
                return -1;
            }

            if (!last_stream)
                return upload ? upload->wait_for(dev, stream) : 0;
            if (last_stream == stream)
                return 0;

            const cudaError_t ret = cudaStreamWaitEvent(stream, event, 0);
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("CUDA buffer wait failed: %s", cudaGetErrorString(ret));
                return -1;
            }
            return 0;
        }

        int prepare(const CudaDevice* dev, cudaStream_t stream)
        {
            if (wait_for(dev, stream) != 0)
                return -1;

            if (!event)
            {
                owner = dev;
                event = dev->acquire_event();
                if (!event)
                    return -1;
            }
            return 0;
        }

        int record(cudaStream_t stream)
        {
            // 读操作也要记录，下一条流覆盖缓存前必须等待读取完成。
            const cudaError_t ret = cudaEventRecord(event, stream);
            if (ret != cudaSuccess)
            {
                failed = true;
                NCNN_LOGE("CUDA buffer event record failed: %s", cudaGetErrorString(ret));
                return -1;
            }
            last_stream = stream;
            return 0;
        }

        Mutex lock;
        bool failed = false;
        std::atomic<bool> abandoned{false};
        std::shared_ptr<CudaWeightUpload> upload;

    private:
        ~CudaAccess()
        {
            if (workspace_bytes)
                owner->adjust_graph_workspace(workspace_bytes, false);
            if (event)
                owner->reclaim_event(event);
            // 无法确认流已结束时，不能将仍可能在用的显存交回自定义池。
            if (abandoned)
                return;

            if (allocator)
                allocator->fastFree(data);
            else
            {
                const cudaError_t ret = cudaFree(data);
                if (ret != cudaSuccess)
                    NCNN_LOGE("CudaMat free failed: %s", cudaGetErrorString(ret));
            }
        }

        int refs = 1;
        CudaAllocator* const allocator;
        void* const data;
        const int device_index;
        size_t workspace_bytes = 0;
        const CudaDevice* owner = nullptr;
        cudaEvent_t event = nullptr;
        cudaStream_t last_stream = nullptr;
    };

    // CUDA 图只录制地址稳定的纯设备操作。一次命令持有一份可执行图及其显存引用。
    class CudaRecordedGraph
    {
    public:
        ~CudaRecordedGraph()
        {
            if (executable)
            {
                const cudaError_t ret = cudaGraphExecDestroy(executable);
                if (ret != cudaSuccess)
                    NCNN_LOGE("CUDA graph executable destroy failed: %s", cudaGetErrorString(ret));
            }
        }

        bool contains(const CudaMat& blob) const
        {
            if (!blob.refcount)
                return false;
            for (const CudaMat& binding : bindings)
            {
                if (binding.refcount == blob.refcount && binding.gpu_data == blob.gpu_data)
                    return true;
            }
            return false;
        }

        // CUDA 公开了复制和填充节点的地址。检查每行的范围，避免重放时访问未保留的显存。
        bool covers(const void* ptr, size_t width, size_t height, size_t pitch) const
        {
            if (!ptr || !width || !height || (height > 1 && pitch < width))
                return false;
            const uintptr_t addr = (uintptr_t)ptr;
            for (const CudaMat& binding : bindings)
            {
                const uintptr_t base = (uintptr_t)binding.gpu_data;
                if (addr < base || addr - base >= binding.alloc_bytes)
                    continue;
                const size_t available = binding.alloc_bytes - (addr - base);
                if (width <= available && (height == 1 || height - 1 <= (available - width) / pitch))
                    return true;
            }
            return false;
        }

        int instantiate(cudaGraph_t graph, bool automatic)
        {
            size_t count = 0;
            cudaError_t ret = cudaGraphGetNodes(graph, nullptr, &count);
            if (automatic && ret == cudaSuccess && !count)
                return CudaCompute::BatchEmpty;
            if (ret != cudaSuccess || !count)
            {
                NCNN_LOGE("CUDA graph has no recorded operations: %s", cudaGetErrorString(ret));
                return -1;
            }

            std::vector<cudaGraphNode_t> nodes(count);
            ret = cudaGraphGetNodes(graph, nodes.data(), &count);
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("CUDA graph node query failed: %s", cudaGetErrorString(ret));
                return -1;
            }
            for (cudaGraphNode_t node : nodes)
            {
                cudaGraphNodeType type;
                ret = cudaGraphNodeGetType(node, &type);
                if (ret != cudaSuccess)
                {
                    NCNN_LOGE("CUDA graph node type query failed: %s", cudaGetErrorString(ret));
                    return -1;
                }
                if (type == cudaGraphNodeTypeKernel)
                    continue;
                if (type == cudaGraphNodeTypeMemset)
                {
                    cudaMemsetParams params = {};
                    ret = cudaGraphMemsetNodeGetParams(node, &params);
                    if (ret != cudaSuccess)
                    {
                        NCNN_LOGE("CUDA graph memset query failed: %s", cudaGetErrorString(ret));
                        return -1;
                    }
                    if (params.elementSize && params.width <= (size_t)-1 / params.elementSize
                        && covers(params.dst, params.width * params.elementSize, params.height, params.pitch))
                        continue;
                }
                if (type == cudaGraphNodeTypeMemcpy)
                {
                    cudaMemcpy3DParms params = {};
                    ret = cudaGraphMemcpyNodeGetParams(node, &params);
                    if (ret != cudaSuccess)
                    {
                        NCNN_LOGE("CUDA graph copy query failed: %s", cudaGetErrorString(ret));
                        return -1;
                    }
                    const cudaExtent& extent = params.extent;
                    if (params.kind == cudaMemcpyDeviceToDevice && !params.srcArray && !params.dstArray && extent.depth == 1
                        && !params.srcPos.x && !params.srcPos.y && !params.srcPos.z && !params.dstPos.x && !params.dstPos.y && !params.dstPos.z
                        && covers(params.srcPtr.ptr, extent.width, extent.height, params.srcPtr.pitch)
                        && covers(params.dstPtr.ptr, extent.width, extent.height, params.dstPtr.pitch))
                        continue;
                }
                if (automatic)
                    return CudaCompute::BatchDirect;
                NCNN_LOGE("Unsupported CUDA graph operation or unbound device memory (node type %d)", (int)type);
                return -1;
            }

#if CUDART_VERSION >= 12000
            ret = cudaGraphInstantiate(&executable, graph, 0);
#else
            ret = cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0);
#endif
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("CUDA graph instantiation failed: %s", cudaGetErrorString(ret));
                return ret == cudaErrorMemoryAllocation ? -100 : -1;
            }

            return 0;
        }

        cudaGraphExec_t executable = nullptr;
        size_t workspace_used = 0;
        std::vector<CudaMat> bindings;
    };

    class CudaComputePrivate
    {
    public:
        explicit CudaComputePrivate(const CudaDevice* _cudadev);
        ~CudaComputePrivate();

        // 按需借用计算流，并取得与该流绑定的显存分配器
        int init();
        int prepare_staging();
        int recycle_uploads();
        static Mutex* source_lock(const CudaMat& src);
        static std::unique_lock<Mutex> lock_source(const CudaMat& src);
        int prepare_source(const CudaMat& src, cudaStream_t& producer, bool allow_peer = false, const std::vector<cudaStream_t>* waited = nullptr);
        int finish_source(cudaStream_t producer, const CudaDevice* owner);
        int borrow(CudaBlobAllocator& allocator);
        bool owns_graph_buffer(const CudaMat& blob) const;
        int launch_graph(const CudaRecordedGraph* batch);

        int retain_graph_storage(CudaMat& blob) const
        {
            if (!blob.access)
                blob.access = new (std::nothrow) CudaAccess(blob, cudadev->info.device_index());
            return blob.access ? 0 : -100;
        }
        CudaAllocator* resolve_allocator(const Option& opt) const;
        int submit(const CudaMat* const* blobs, size_t count, const std::function<int(cudaStream_t)>& enqueue);

        // 图工作区的访问记录仅持有整块内存的所有权。它仍然归本流分配器管理，
        // 与普通流内张量一样使用流序释放和跨流双向依赖。
        static bool tracks_events(const CudaMat& blob)
        {
            return blob.access && (!blob.allocator || blob.allocator->type != CudaAllocator::Blob);
        }

        template<class F>
        int copy(const CudaMat& first, const CudaMat* second, const F& enqueue)
        {
            if (!tracks_events(first) && (!second || !tracks_events(*second)))
                return enqueue(stream);

            // 内置分配器的流依赖已在复制入口处理，这里只登记自定义显存。
            const CudaMat* blobs[] = {tracks_events(first) ? &first : nullptr, second && tracks_events(*second) ? second : nullptr};
            return submit(blobs, second ? 2 : 1, enqueue);
        }

        // 在同一条计算流上提交上传、下载和设备间复制
        int upload_converted(const Mat& src, CudaMat& dst, const Option& opt);
        int upload(const Mat& src, CudaMat& dst, const Option& opt);
        int download(const CudaMat& src, Mat& dst, const Option& opt);
        int clone(const CudaMat& src, CudaMat& dst, const Option& opt);

        // 等待计算和传输完成，回写下载结果并释放临时引用
        int wait(bool* complete = nullptr);

        // 直接下载时只保留目标 Mat，转换精度或指定分配器时额外持有暂存区
        struct Download
        {
            CudaMat source;
            CudaMat staging;
            Mat destination;
            Option opt;
        };

        const CudaDevice* const cudadev;
        cudaStream_t stream = nullptr;

        // 外部流和它的分配器归调用方所有，不进入设备的空闲池。
        bool borrowed = false;
        CudaAllocator* blob_allocator = nullptr;
        CudaAllocator* staging_allocator = nullptr;

        // 记录本轮首个错误，以及计算流上是否有待同步的工作
        int status = 0;
        bool pending = false;

        // 流内目标由流序释放或自定义访问记录保护，上传只需保留页锁定缓冲区。
        std::vector<CudaMat> uploads;
        size_t upload_bytes = 0;
        size_t upload_remaining = 0;
        cudaEvent_t upload_ready = nullptr;
        std::vector<CudaMat> sealed_uploads;
        std::vector<Download> downloads;
        std::unique_ptr<CudaRecordedGraph> graph;
        // 借用流的缓存不能比借用命令活得更久。缓存内容和模型关联由 Net 管理。
        std::shared_ptr<CudaBatchCache> borrowed_batches;

        // 仅保留需要延长生命周期的张量，例如由其他计算流提供的输入
        std::vector<CudaMat> references;
        std::unordered_set<CudaAccess*> accesses;
    };

    // 录制在当前主机线程内完成。异常退出也要结束 capture，避免流带着录制状态回到池里。
    class CudaCaptureScope
    {
    public:
        CudaCaptureScope(CudaComputePrivate* _cmd, const CudaRecordedGraph& _recording, CudaMat* _workspace)
            : cmd(_cmd), recording(_recording), workspace(_workspace)
        {
        }

        ~CudaCaptureScope()
        {
            if (current == this)
            {
                cmd->status = -1;
                end();
            }
            if (graph)
            {
                const cudaError_t ret = cudaGraphDestroy(graph);
                if (ret != cudaSuccess)
                    NCNN_LOGE("CUDA graph destroy failed: %s", cudaGetErrorString(ret));
            }
        }

        int begin()
        {
            const cudaError_t ret = static_cast<CudaBlobAllocator*>(cmd->blob_allocator)->begin_capture();
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("CUDA stream capture begin failed: %s", cudaGetErrorString(ret));
                return -1;
            }

            current = this;
            return 0;
        }

        int end()
        {
            current = nullptr;
            CudaBlobAllocator* allocator = static_cast<CudaBlobAllocator*>(cmd->blob_allocator);
            const cudaError_t ret = allocator->end_capture(graph);
            for (cublasHandle_t handle : blas_handles)
            {
                if (allocator->restore_cublas_workspace(handle) != 0)
                    cmd->status = -1;
            }
            if (ret != cudaSuccess || !graph)
            {
                NCNN_LOGE("CUDA stream capture end failed: %s", cudaGetErrorString(ret));
                return -1;
            }

            return 0;
        }

        static bool reject()
        {
            if (!current)
                return false;
            NCNN_LOGE("CUDA graph recording requires preallocated, device-only operations on one command");
            current->cmd->status = -1;
            return true;
        }

        static thread_local CudaCaptureScope* current;
        CudaComputePrivate* const cmd;
        const CudaRecordedGraph& recording;
        CudaMat* const workspace;
        CudaCompute::Batch* batch = nullptr;
        // 同一条流的录制顺序就是执行顺序。仅记录仍有引用的区间，按地址排序。
        // 在主机释放最后一份引用后，后续节点可以复用这段空间。
        struct Slice
        {
            size_t offset;
            size_t end;
        };
        std::vector<Slice> live;
        size_t used = 0;
        std::vector<cudaEvent_t> prerequisites;
        CudaMat blas_workspace;
        std::vector<cublasHandle_t> blas_handles;
        int bind_cublas_workspace(cublasHandle_t handle);
        bool cudnn_deferred = false;
        cudaGraph_t graph = nullptr;
    };

    thread_local CudaCaptureScope* CudaCaptureScope::current = nullptr;

    bool CudaComputePrivate::owns_graph_buffer(const CudaMat& blob) const
    {
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (!capture || capture->cmd != this || blob.empty())
            return false;
        return (capture->workspace && blob.access == capture->workspace->access) || capture->recording.contains(blob);
    }

    int CudaCaptureScope::bind_cublas_workspace(cublasHandle_t handle)
    {
        if (!workspace || std::find(blas_handles.begin(), blas_handles.end(), handle) != blas_handles.end())
            return 0;

        // 同一条流串行执行各次矩阵乘。复用一块 256 字节对齐的显存，避免 cuBLAS
        // 在图内生成隐式分配和释放节点，也让填充节点的目标地址可验证。
        if (blas_workspace.empty())
        {
            const int bytes = (cmd->cudadev->info.hw_compute_capability_major() >= 9 ? 32 : 4) << 20;
            blas_workspace.create(bytes, (size_t)1u, cmd->blob_allocator);
            if (blas_workspace.empty())
                return -100;
        }
        blas_handles.push_back(handle);
        const cublasStatus_t status = cublasSetWorkspace(handle, blas_workspace.gpu_data, blas_workspace.alloc_bytes);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("CUDA cuBLAS graph workspace setup failed (%d)", (int)status);
            cmd->status = -1;
            return -1;
        }
        return 0;
    }

    bool CudaCompute::allocate_graph_buffer(CudaMat& blob)
    {
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (!capture)
            return false;

        CudaMat* arena = capture->workspace;
        if ((!arena && !capture->batch) || blob.allocator != capture->cmd->blob_allocator)
        {
            CudaCaptureScope::reject();
            blob.release();
            return true;
        }

        // 只划分已分配的固定地址，录制期间不向 CUDA 申请新显存。每个视图独立计数，
        // 避免影响 lightmode 的原地判断。输出离开命令后仍可通过共享所有权保留底层显存。
        size_t offset = 0;
        auto position = capture->live.begin();
        for (; position != capture->live.end(); ++position)
        {
            if (offset <= position->offset && blob.alloc_bytes <= position->offset - offset)
                break;
            offset = alignSize(position->end, 256);
        }
        if (!arena || offset > (size_t)arena->w || blob.alloc_bytes > (size_t)arena->w - offset)
        {
            if (capture->batch)
            {
                // 自动录制可放弃本次试录，在流外扩容后重新录制。未提交任何推理。
                capture->batch->required = std::max(capture->batch->required, offset + blob.alloc_bytes);
                blob.release();
                return true;
            }
            NCNN_LOGE("CUDA graph workspace exhausted: need %zu bytes at offset %zu, capacity %d", blob.alloc_bytes, offset, arena->w);
            capture->cmd->status = -100;
            blob.release();
            return true;
        }
        capture->live.insert(position, CudaCaptureScope::Slice{offset, offset + blob.alloc_bytes});
        blob.refcount = new (std::nothrow) int(1);
        if (!blob.refcount)
        {
            capture->cmd->status = -100;
            blob.release();
            return true;
        }
        blob.gpu_data = (unsigned char*)arena->gpu_data + offset;
        blob.access = arena->access;
        blob.access->addref();
        capture->used = std::max(capture->used, offset + blob.alloc_bytes);
        return true;
    }

    // 一次提交可能同时访问多个张量。已存在的存储按固定顺序加锁，别名只登记一次。
    // 新输出和临时张量在同步执行的主机回调中创建，还未发布给其他线程。
    class CudaAccessScope
    {
    public:
        explicit CudaAccessScope(CudaComputePrivate* _cmd) : cmd(_cmd) {}

        ~CudaAccessScope()
        {
            if (current == this)
            {
                // 回调异常退出，不能再把旧事件当成本次访问的完成点。
                current = nullptr;
                cmd->status = -1;
                for (CudaAccess* access : buffers)
                    access->failed = true;
                finish_streams();
            }
        }

        int add(CudaAccess* access)
        {
            locks.emplace_back(access->lock);
            cmd->pending = true;
            if (access->prepare(cmd->cudadev, cmd->stream) != 0)
            {
                locks.pop_back();
                return -1;
            }

            if (cmd->accesses.insert(access).second)
                access->addref();
            buffers.push_back(access);
            return 0;
        }

        bool contains(CudaAccess* access) const
        {
            return std::find(buffers.begin(), buffers.end(), access) != buffers.end();
        }

        bool contains_source(const CudaMat& blob) const
        {
            const void* id = blob.refcount ? (const void*)blob.refcount : blob.gpu_data;
            return std::find(sources.begin(), sources.end(), id) != sources.end();
        }

        int add_source(const CudaMat& blob)
        {
            if (contains_source(blob))
                return 0;

            // 回调可能释放最后一个别名，先保留跨流输入，避免提前触发原流上的释放。
            cudaStream_t producer = nullptr;
            if (cmd->prepare_source(blob, producer, false, &producers) != 0)
                return -1;

            sources.push_back(blob.refcount ? (const void*)blob.refcount : blob.gpu_data);
            cmd->references.push_back(blob);
            cmd->pending = true;
            if (producer)
                producers.push_back(producer);
            return 0;
        }

        int finish_streams()
        {
            int ret = 0;
            for (cudaStream_t producer : producers)
            {
                if (cmd->finish_source(producer, cmd->cudadev) != 0)
                    ret = -1;
            }
            return ret;
        }

        int run(const std::function<int(cudaStream_t)>& enqueue)
        {
            current = this;
            cmd->pending = true;
            int ret = enqueue(cmd->stream);
            current = nullptr;
            if (ret == 0)
                ret = cmd->status;

            // 即便提交中途失败，也可能已经有工作入队，仍需记录完成点。
            for (CudaAccess* access : buffers)
            {
                if (access->record(cmd->stream) != 0 && ret == 0)
                    ret = -1;
            }
            const int stream_ret = finish_streams();
            return ret == 0 ? stream_ret : ret;
        }

        static thread_local CudaAccessScope* current;
        CudaComputePrivate* const cmd;
        std::vector<CudaAccess*> buffers;
        std::vector<cudaStream_t> producers;
        std::vector<const void*> sources;
        std::vector<std::unique_lock<Mutex> > locks;
    };

    thread_local CudaAccessScope* CudaAccessScope::current = nullptr;

    int CudaComputePrivate::submit(const CudaMat* const* blobs, size_t count, const std::function<int(cudaStream_t)>& enqueue)
    {
        if (status != 0)
            return status;
        if (!enqueue || (count && !blobs))
            return -1;

        CudaAccessScope* active = CudaAccessScope::current;
        if (active)
        {
            // 层内 record_clone 等复用外层的锁和完成事件，禁止反向追加已存在的锁。
            if (active->cmd != this)
                return -1;
            for (size_t i = 0; i < count; ++i)
            {
                const CudaMat* blob = blobs[i];
                if (!blob || blob->empty() || blob->allocator == blob_allocator)
                    continue;
                if (tracks_events(*blob) ? !active->contains(blob->access) : !active->contains_source(*blob))
                {
                    NCNN_LOGE("Nested CUDA submission uses an undeclared buffer");
                    return -1;
                }
            }
            const int ret = enqueue(stream);
            return ret != 0 ? ret : status;
        }

        CudaAccessScope scope(this);
        // 不同主机线程可能同时借用同一原流上的显存。按固定顺序锁住提交区间，
        // 使等待、提交、回传完成事件不可交错。这里只保护主机入队，不等待 GPU。
        std::vector<Mutex*> stream_locks;
        for (size_t i = 0; i < count; ++i)
        {
            const CudaMat* blob = blobs[i];
            if (!blob || blob->empty())
                continue;
            Mutex* lock = source_lock(*blob);
            if (lock)
                stream_locks.push_back(lock);
        }
        std::sort(stream_locks.begin(), stream_locks.end(), std::less<Mutex*>());
        stream_locks.erase(std::unique(stream_locks.begin(), stream_locks.end()), stream_locks.end());
        for (Mutex* lock : stream_locks)
            scope.locks.emplace_back(*lock);

        std::vector<CudaAccess*> ordered;
        for (size_t i = 0; i < count; ++i)
        {
            const CudaMat* blob = blobs[i];
            if (!blob || blob->empty())
                continue;
            if (tracks_events(*blob))
                ordered.push_back(blob->access);
            else if (blob->allocator != blob_allocator && scope.add_source(*blob) != 0)
                return -1;
        }
        std::sort(ordered.begin(), ordered.end(), std::less<CudaAccess*>());
        ordered.erase(std::unique(ordered.begin(), ordered.end()), ordered.end());

        for (CudaAccess* access : ordered)
        {
            if (scope.add(access) != 0)
                return -1;
        }
        return scope.run(enqueue);
    }

    int CudaCompute::init_access(CudaMat& blob)
    {
        // 内置流分配器和传输缓存已有自己的生命周期，不分配额外事件。
        if (blob.allocator && blob.allocator->type != CudaAllocator::Custom)
            return 0;

        int device = -1;
        if (blob.allocator)
        {
            if (!blob.allocator->cudadev || !blob.allocator->cudadev->is_valid())
                return -1;
            device = blob.allocator->cudadev->info.device_index();
        }
        else
        {
            const cudaError_t ret = cudaGetDevice(&device);
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("CUDA allocation device query failed: %s", cudaGetErrorString(ret));
                return -1;
            }
        }

        blob.access = new (std::nothrow) CudaAccess(blob, device);
        if (!blob.access)
            return -100;

        CudaAccessScope* active = CudaAccessScope::current;
        if (active && active->add(blob.access) != 0)
        {
            active->cmd->status = -1;
            return -1;
        }
        return 0;
    }

    void CudaCompute::release_access(const CudaMat& blob)
    {
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (capture && capture->workspace && blob.access == capture->workspace->access)
        {
            const size_t offset = (uintptr_t)blob.gpu_data - (uintptr_t)capture->workspace->gpu_data;
            for (auto it = capture->live.begin(); it != capture->live.end(); ++it)
            {
                if (it->offset == offset)
                {
                    capture->live.erase(it);
                    break;
                }
            }
        }
        blob.access->release();
    }

    // 通过设备索引取得长期存活的设备，防止输出张量依赖调用者栈上的 CudaDevice
    static const CudaDevice* resolve_cuda_device(const CudaDevice* dev)
    {
        return dev && dev->is_valid() ? get_gpu_device_cuda(dev->info.device_index()) : nullptr;
    }

    CudaComputePrivate::CudaComputePrivate(const CudaDevice* _cudadev)
        : cudadev(_cudadev)
    {
    }

    CudaComputePrivate::~CudaComputePrivate()
    {
        wait();
        graph.reset();
        borrowed_batches.reset();
        if (!stream)
            return;

        if (!pending)
        {
            if (!borrowed)
                cudadev->reclaim_stream(stream);
            return;
        }

        // 无法确认传输已结束时，隔离该流以及设备持有的页锁定内存和跨流输入
        for (CudaAccess* access : accesses)
        {
            access->abandoned = true;
            access->release();
        }
        for (const CudaMat& staging : uploads)
            cudadev->retain_failed_buffer(staging);
        for (const CudaMat& staging : sealed_uploads)
            cudadev->retain_failed_buffer(staging);
        for (Download& download : downloads)
        {
            if (!download.staging.empty())
                cudadev->retain_failed_buffer(download.staging);
            else if (!download.destination.empty())
                // 流状态未知，保持该块在设备池的已借出列表中，随设备销毁。
                download.destination.addref();
            if (download.source.allocator != blob_allocator)
                cudadev->retain_failed_buffer(download.source);
        }
        for (const CudaMat& reference : references)
        {
            if (reference.allocator && reference.allocator->cudadev)
                reference.allocator->cudadev->retain_failed_buffer(reference);
        }
    }

    int CudaComputePrivate::borrow(CudaBlobAllocator& allocator)
    {
        borrowed = true;
        cudaStream_t external = allocator.stream();
        if (!cudadev || !external || external == cudaStreamLegacy || external == cudaStreamPerThread)
        {
            NCNN_LOGE("CUDA compute requires an explicit external stream");
            return -1;
        }

        ScopedCudaDevice scope;
        if (scope.select(cudadev) != 0)
            return -1;

        unsigned int flags = 0;
        const cudaError_t ret = cudaStreamGetFlags(external, &flags);
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("invalid external CUDA stream: %s", cudaGetErrorString(ret));
            return -1;
        }
        blob_allocator = &allocator;
        stream = external;
        return 0;
    }

    int CudaComputePrivate::init()
    {
        if (status != 0 || stream)
            return status;

        if (!cudadev || borrowed)
        {
            NCNN_LOGE("invalid CUDA compute device or external stream");
            return -1;
        }

        stream = cudadev->acquire_stream(blob_allocator);
        if (!stream)
        {
            NCNN_LOGE("failed to acquire CUDA compute stream on device %d", cudadev->info.device_index());
            return -1;
        }

        return 0;
    }

    int CudaComputePrivate::prepare_staging()
    {
        if (init() != 0)
            return -1;

        // 纯设备计算和设备内复制无需创建页锁定内存缓存
        if (!staging_allocator)
            staging_allocator = cudadev->staging_allocator();
        if (!staging_allocator)
        {
            NCNN_LOGE("failed to acquire CUDA staging allocator");
            return -1;
        }

        return 0;
    }

    // 连续上传时用一个事件标记已经入队的一批主机快照。查询未完成则继续入队，
    // 不在主机上等待 GPU。短队列直接在 query 或 submit_and_wait 时回收。
    int CudaComputePrivate::recycle_uploads()
    {
        if (!sealed_uploads.empty())
        {
            const cudaError_t ret = cudaEventQuery(upload_ready);
            if (ret == cudaErrorNotReady)
                return 0;
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("CUDA upload completion query failed: %s", cudaGetErrorString(ret));
                return -1;
            }
            sealed_uploads.clear();
        }

        // 按块数或总容量设置下一次事件，避免为每份小输入插入事件。
        if (uploads.size() < 32 && upload_bytes < (8u << 20))
            return 0;

        if (!upload_ready)
        {
            upload_ready = cudadev->acquire_event();
            if (!upload_ready)
                return -1;
        }

        const cudaError_t ret = cudaEventRecord(upload_ready, stream);
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("CUDA upload completion record failed: %s", cudaGetErrorString(ret));
            return -1;
        }
        sealed_uploads.swap(uploads);
        upload_bytes = 0;
        upload_remaining = 0;
        return 0;
    }

    Mutex* CudaComputePrivate::source_lock(const CudaMat& src)
    {
        if (!src.allocator || src.allocator->type != CudaAllocator::Blob)
            return nullptr;

        return &static_cast<const CudaBlobAllocator*>(src.allocator)->submission_lock();
    }

    std::unique_lock<Mutex> CudaComputePrivate::lock_source(const CudaMat& src)
    {
        // 嵌套复制复用外层提交持有的锁。自定义显存另由 CudaAccess 保护。
        Mutex* lock = CudaAccessScope::current ? nullptr : source_lock(src);
        return lock ? std::unique_lock<Mutex>(*lock) : std::unique_lock<Mutex>();
    }

    int CudaComputePrivate::prepare_source(const CudaMat& src, cudaStream_t& producer, bool allow_peer, const std::vector<cudaStream_t>* waited)
    {
        producer = nullptr;
        if (!src.gpu_data || !valid_cuda_copy_layout(src)
            || (src.cstep * (src.c - 1) + (size_t)src.w * src.h * src.d) * src.elemsize > src.alloc_bytes)
        {
            NCNN_LOGE("invalid CUDA source tensor layout");
            return -1;
        }

        CudaAccessScope* active = CudaAccessScope::current;
        if (active && active->cmd != this)
        {
            NCNN_LOGE("Nested CUDA copies must use the active command");
            return -1;
        }

        if (src.allocator == blob_allocator)
            return 0;

        // 外层已持有这些张量并负责记录完成事件，嵌套复制不得绕过输入声明。
        if (active)
        {
            if (tracks_events(src) ? active->contains(src.access) : active->contains_source(src))
                return 0;
            NCNN_LOGE("Nested CUDA copy uses an undeclared buffer");
            return -1;
        }

        // 自定义显存和直接分配的显存在同一把锁内检查设备、等待和记录事件。
        if (tracks_events(src))
            return 0;

        if (!src.allocator)
        {
            // 外部借用视图没有访问状态，需从指针取得设备归属
            cudaPointerAttributes attr = {};
            const cudaError_t ret = cudaPointerGetAttributes(&attr, src.gpu_data);
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("CUDA source pointer query failed: %s", cudaGetErrorString(ret));
                return -1;
            }
            if (attr.type != cudaMemoryTypeDevice || attr.device != cudadev->info.device_index())
            {
                NCNN_LOGE("invalid CUDA source pointer on device %d", cudadev->info.device_index());
                return -1;
            }
            return 0;
        }

        if (src.allocator->type == CudaAllocator::Staging || src.allocator->type == CudaAllocator::WeightStaging)
        {
            NCNN_LOGE("CUDA staging memory cannot be used as a device tensor");
            return -1;
        }

        const CudaDevice* owner = src.allocator->cudadev;
        if (!owner)
        {
            NCNN_LOGE("CUDA source allocator has no device");
            return -1;
        }

        const cudaStream_t source_stream = owner->allocation_stream(src.allocator);
        if (owner->info.device_index() != cudadev->info.device_index())
        {
            // 仅对启用了 P2P 的设备间复制开放对端默认池
            if (!allow_peer || !source_stream || source_stream == cudaStreamPerThread || owner->enable_pool_access(cudadev->info.device_index()) != 0)
            {
                NCNN_LOGE("CUDA device %d cannot access input on device %d", cudadev->info.device_index(), owner->info.device_index());
                return -1;
            }
        }
        else if (!source_stream || source_stream == stream)
        {
            // 同一条流上的任务已经有序。
            return 0;
        }

        if (source_stream == cudaStreamPerThread)
        {
            NCNN_LOGE("CUDA per-thread default stream has no stable cross-thread identity");
            return -1;
        }
        // submit 已经按固定顺序锁住所有来源。一次事件可以覆盖这条流的全部输入，
        // 仍然逐个校验布局、设备和存储生命周期。同一次提交只需归还一次读写权。
        if (waited && std::find(waited->begin(), waited->end(), source_stream) != waited->end())
            return 0;
        if (cudadev->wait_cuda_peer_stream(owner, source_stream, stream) != 0)
            return -1;

        producer = source_stream;
        pending = true;
        return 0;
    }

    int CudaComputePrivate::finish_source(cudaStream_t producer, const CudaDevice* owner)
    {
        // 归还读写权。只在跨流时记录完成事件，原流的后续覆盖或释放必须排在这次访问之后。
        if (owner->wait_cuda_peer_stream(cudadev, stream, producer) == 0)
            return 0;

        // 事件提交失败，不能让原流提前回收显存。仅等待当前流，不在访问锁内释放引用。
        const cudaError_t ret = cudaStreamSynchronize(stream);
        if (ret != cudaSuccess)
            NCNN_LOGE("CUDA stream dependency recovery failed: %s", cudaGetErrorString(ret));
        return -1;
    }

    CudaAllocator* CudaComputePrivate::resolve_allocator(const Option& opt) const
    {
        CudaAllocator* allocator = opt.blob_cudaallocator;
        if (!allocator || allocator == blob_allocator)
            return blob_allocator;

        if (!allocator->cudadev || allocator->cudadev->info.device_index() != cudadev->info.device_index())
        {
            NCNN_LOGE("CUDA blob allocator does not belong to device %d", cudadev->info.device_index());
            return nullptr;
        }

        // 旧入口传入的默认流分配器不能与非阻塞计算流混用
        const cudaStream_t allocator_stream = cudadev->allocation_stream(allocator);
        if (allocator_stream == cudaStreamLegacy)
            return blob_allocator;
        if (allocator_stream)
        {
            NCNN_LOGE("CUDA blob allocator belongs to another compute stream");
            return nullptr;
        }

        // 外部自定义分配器需保证返回的显存可立即在当前流上使用
        if (allocator->type == CudaAllocator::Custom)
            return allocator;
        NCNN_LOGE("CUDA blob allocator is incompatible with the compute stream");
        return nullptr;
    }

    int CudaComputePrivate::upload(const Mat& src, CudaMat& dst, const Option& opt)
    {
        if (CudaCaptureScope::reject() || (CudaAccessScope::current && CudaAccessScope::current->cmd != this))
            return -1;
        if (!src.data || src.n != 1 || src.elempack != 1 || !valid_cuda_copy_layout(src))
        {
            NCNN_LOGE("invalid CUDA upload shape or packing");
            return -1;
        }

        ScopedCudaDevice scope;
        if (scope.select(cudadev) != 0 || prepare_staging() != 0)
            return -1;

        CudaAllocator* allocator = resolve_allocator(opt);
        if (!allocator)
            return -1;

        const size_t channel_size = (size_t)src.w * src.h * src.d;
        const size_t width = channel_size * src.elemsize;
        std::unique_lock<Mutex> guard;
        if (dst.empty())
        {
            dst.create_like(src, allocator);
            if (dst.empty())
            {
                NCNN_LOGE("CUDA upload destination allocation failed");
                return -100;
            }
        }
        else
        {
            // 显式更新固定输入。共享图持有额外引用，不能调用 create_like 重新分配。
            if (!dst.refcount || dst.allocator != blob_allocator || allocator != blob_allocator || !valid_cuda_copy_layout(dst)
                || dst.dims != src.dims || dst.w != src.w || dst.h != src.h || dst.d != src.d || dst.c != src.c
                || dst.elemsize != src.elemsize || (dst.cstep * (dst.c - 1) + channel_size) * dst.elemsize > dst.alloc_bytes)
            {
                NCNN_LOGE("CUDA upload requires a matching preallocated tensor on this stream");
                return -1;
            }
            guard = lock_source(dst);
        }

        // 显存分配本身也可能是流上的异步任务
        pending = true;
        const size_t bytes = width * src.c;
        if (upload_remaining < bytes)
        {
            if (recycle_uploads() != 0)
                return -1;

            // 长队列的小快照可共用页锁定内存。每块最多为当前请求的 16 倍，且不超过 64 KiB。
            if ((upload_ready || uploads.size() >= 8) && bytes < (64u << 10))
                uploads.emplace_back((int)std::min(alignSize(bytes, 16) * 16, (size_t)64u << 10), (size_t)1u, staging_allocator);
            else
                uploads.emplace_back((int)(channel_size * src.c), src.elemsize, staging_allocator);

            if (uploads.back().empty())
            {
                uploads.pop_back();
                NCNN_LOGE("CUDA upload staging allocation failed");
                return -100;
            }
            upload_remaining = uploads.back().alloc_bytes;
            upload_bytes += upload_remaining;
        }

        // 立即保存输入快照。提交失败也保留之前已入队的快照，直到能确认传输已完成。
        const CudaMat& block = uploads.back();
        unsigned char* staging = (unsigned char*)block.gpu_data + (block.alloc_bytes - upload_remaining);
        upload_remaining -= alignSize(bytes, 16);
        copy_cuda_host_channels(staging, width, src.data, src.cstep * src.elemsize, width, src.c);
        return copy(dst, nullptr, [&](cudaStream_t s) {
            return copy_cuda_channels_async(dst.gpu_data, dst.cstep * dst.elemsize, staging, width,
                                            width, src.c, cudaMemcpyHostToDevice, s);
        });
    }

    int CudaComputePrivate::download(const CudaMat& src, Mat& dst, const Option& opt)
    {
        if (CudaCaptureScope::reject())
            return -1;
        ScopedCudaDevice scope;
        std::unique_lock<Mutex> guard = lock_source(src);
        cudaStream_t producer = nullptr;
        if (scope.select(cudadev) != 0 || prepare_staging() != 0 || prepare_source(src, producer) != 0)
            return -1;

        const size_t channel_size = (size_t)src.w * src.h * src.d;
        const size_t width = channel_size * src.elemsize;

        bool direct = false;
        // 按设备存储精度传输，等待完成后再写入预分配的 FP32 输出
        if (src.elemsize == 2u && (opt.use_bf16_storage || opt.use_fp16_storage))
        {
            if (src.dims == 1)
                dst.create(src.w, (size_t)4u, 1, opt.blob_allocator);
            if (src.dims == 2)
                dst.create(src.w, src.h, (size_t)4u, 1, opt.blob_allocator);
            if (src.dims == 3)
                dst.create(src.w, src.h, src.c, (size_t)4u, 1, opt.blob_allocator);
            if (src.dims == 4)
                dst.create(src.w, src.h, src.d, src.c, (size_t)4u, 1, opt.blob_allocator);
        }
        else
        {
            // 默认输出由设备共享池持有，最后一个 Mat 引用释放后才可复用。
            if (!opt.blob_allocator)
            {
                dst.create_like(src, static_cast<CudaStagingAllocator*>(staging_allocator)->host_allocator());
                direct = !dst.empty();
            }
            if (!direct)
                dst.create_like(src, opt.blob_allocator);
        }

        if (dst.empty())
        {
            NCNN_LOGE("CUDA download destination allocation failed");
            return -100;
        }

        // 每次下载保留各自的选项，允许同一条流上交错记录下载和原样复制
        // 本流图输出的回读按流排序。保留整个工作区，不把已提交的回读误认为
        // 调用方仍持有可见输出，否则连续多帧会为每帧重新捕获一张图。
        const bool local_view = src.allocator == blob_allocator && src.access;
        if (local_view && accesses.insert(src.access).second)
            src.access->addref();
        downloads.push_back({local_view || tracks_events(src) ? CudaMat() : src, CudaMat(), dst, opt});
        Download& download = downloads.back();

        void* target = dst.data;
        size_t pitch = dst.cstep * dst.elemsize;
        if (!direct)
        {
            // 原样拷贝使用紧凑缓冲区，精度转换时保持 Mat 的通道对齐
            if (dst.elemsize == src.elemsize)
                download.staging.create((int)(channel_size * src.c), src.elemsize, staging_allocator);
            else
                download.staging.create_like(src, staging_allocator);

            if (download.staging.empty())
            {
                downloads.pop_back();
                NCNN_LOGE("CUDA download staging allocation failed");
                return -100;
            }
            target = download.staging.gpu_data;
            pitch = dst.elemsize == src.elemsize ? width : download.staging.cstep * src.elemsize;
        }

        pending = true;
        const int ret = copy(src, nullptr, [&](cudaStream_t s) {
            return copy_cuda_channels_async(target, pitch, src.gpu_data, src.cstep * src.elemsize,
                                            width, src.c, cudaMemcpyDeviceToHost, s);
        });
        if (ret != 0 && !direct)
            download.destination.release();
        if (producer && finish_source(producer, src.allocator->cudadev) != 0 && ret == 0)
            return -1;
        return ret;
    }

    int CudaComputePrivate::clone(const CudaMat& src, CudaMat& dst, const Option& opt)
    {
        if (CudaCaptureScope::current)
        {
            // 网络的共享输入和原地分支需要深拷贝。录制期间只允许本流的设备内复制，
            // 源和目标地址在实例化时再次按图绑定范围核对。
            if (CudaCaptureScope::current->cmd != this || (!CudaCaptureScope::current->workspace && !CudaCaptureScope::current->batch)
                || src.allocator != blob_allocator || (opt.blob_cudaallocator && opt.blob_cudaallocator != blob_allocator)
                || src.empty() || !valid_cuda_copy_layout(src)
                || (src.cstep * (src.c - 1) + (size_t)src.w * src.h * src.d) * src.elemsize > src.alloc_bytes)
            {
                CudaCaptureScope::reject();
                return -1;
            }
            dst.create_like(src, blob_allocator);
            if (dst.empty())
                return -100;
            const size_t width = (size_t)src.w * src.h * src.d * src.elemsize;
            return copy_cuda_channels_async(dst.gpu_data, dst.cstep * dst.elemsize, src.gpu_data, src.cstep * src.elemsize,
                                            width, src.c, cudaMemcpyDeviceToDevice, stream);
        }
        ScopedCudaDevice scope;
        std::unique_lock<Mutex> guard = lock_source(src);
        cudaStream_t producer = nullptr;
        if (scope.select(cudadev) != 0 || init() != 0 || prepare_source(src, producer, opt.use_p2p) != 0)
            return -1;

        CudaAllocator* allocator = resolve_allocator(opt);
        if (!allocator)
            return -1;

        if (dst.empty())
            dst.create_like(src, allocator);
        else if (dst.allocator != blob_allocator || dst.allocator != allocator || !dst.refcount || dst.gpu_data == src.gpu_data
                 || dst.dims != src.dims || dst.w != src.w || dst.h != src.h || dst.d != src.d || dst.c != src.c || dst.elemsize != src.elemsize)
        {
            NCNN_LOGE("CUDA batch input does not match its fixed storage");
            return -1;
        }
        if (dst.empty())
        {
            NCNN_LOGE("CUDA clone destination allocation failed");
            return -100;
        }

        // 同流分配器按提交顺序释放显存，其他分配器的张量需保留到复制完成
        pending = true;
        if (src.allocator != blob_allocator && !tracks_events(src))
            references.push_back(src);
        if (dst.allocator != blob_allocator && !tracks_events(dst))
            references.push_back(dst);

        const size_t width = (size_t)src.w * src.h * src.d * src.elemsize;
        if (producer && src.allocator->cudadev->info.device_index() != cudadev->info.device_index())
        {
            if (src.cstep != dst.cstep)
            {
                NCNN_LOGE("CUDA peer copy requires matching channel strides");
                return -1;
            }

            const CudaDevice* owner = src.allocator->cudadev;
            const size_t bytes = (src.c - 1) * src.cstep * src.elemsize + width;
            const int ret = copy(dst, nullptr, [&](cudaStream_t s) {
                const cudaError_t err = cudaMemcpyPeerAsync(dst.gpu_data, cudadev->info.device_index(), src.gpu_data, owner->info.device_index(), bytes, s);
                if (err == cudaSuccess)
                    return 0;
                NCNN_LOGE("CUDA peer copy failed: %s", cudaGetErrorString(err));
                return err == cudaErrorMemoryAllocation ? -100 : -1;
            });
            if (ret != 0)
                return ret;

            return finish_source(producer, owner);
        }

        const int ret = copy(src, &dst, [&](cudaStream_t s) {
            return copy_cuda_channels_async(dst.gpu_data, dst.cstep * dst.elemsize, src.gpu_data, src.cstep * src.elemsize,
                                            width, src.c, cudaMemcpyDeviceToDevice, s);
        });
        if (producer && finish_source(producer, src.allocator->cudadev) != 0 && ret == 0)
            return -1;
        return ret;
    }

    int CudaComputePrivate::wait(bool* complete)
    {
        if (complete)
            *complete = false;
        if (CudaCaptureScope::current && CudaCaptureScope::current->cmd == this && CudaCaptureScope::reject())
            return -1;
        if (CudaAccessScope::current && CudaAccessScope::current->cmd == this)
        {
            NCNN_LOGE("Cannot wait for a CUDA command inside its submission");
            return -1;
        }

        // reset 保留流及分配器，两次等待之间仍可能有新的外部工作入队。
        if (!stream)
        {
            if (complete)
                *complete = true;
            return status;
        }

        // 显式等待后，调用方仍可能通过借用的句柄继续入队。空闲流无需重复同步。
        cudaError_t ret = cudaErrorNotReady;
        if (complete || !pending)
            ret = cudaStreamQuery(stream);
        if (ret == cudaErrorNotReady)
        {
            if (complete)
                return status;
            ret = cudaStreamSynchronize(stream);
        }
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("CUDA compute stream failed: %s", cudaGetErrorString(ret));
            pending = true;
            if (status == 0)
                status = -1;
            return status;
        }

        for (Download& download : downloads)
        {
            Mat& dst = download.destination;
            if (dst.empty() || download.staging.empty())
                continue;
            const CudaMat& staging = download.staging;
            if (staging.elemsize == dst.elemsize)
            {
                const size_t width = (size_t)dst.w * dst.h * dst.d * dst.elemsize;
                copy_cuda_host_channels(dst.data, dst.cstep * dst.elemsize, staging.gpu_data, width, width, dst.c);
                continue;
            }

            // 直接从页锁定内存读取 16 位数据，省去一次主存拷贝
            Mat src(staging.w, staging.h, staging.d, staging.c, staging.gpu_data, staging.elemsize);
            src.dims = staging.dims;

            const Option& opt = download.opt;
            const void* data = dst.data;
            if (opt.use_bf16_storage)
                cast_bfloat16_to_float32(src, dst, opt);
            else
                cast_float16_to_float32(src, dst, opt);

            if (dst.data != data && status == 0)
            {
                NCNN_LOGE("CUDA download cast failed to write the allocated output");
                status = -100;
            }
        }

        if (complete)
            *complete = true;
        pending = false;
        uploads.clear();
        sealed_uploads.clear();
        upload_bytes = 0;
        upload_remaining = 0;
        if (upload_ready)
        {
            cudadev->reclaim_event(upload_ready);
            upload_ready = nullptr;
        }
        downloads.clear();
        references.clear();
        for (CudaAccess* access : accesses)
            access->release();
        accesses.clear();
        return status;
    }

    CudaCompute::CudaCompute(const CudaDevice* _cudadev)
        : cudadev(resolve_cuda_device(_cudadev)), d(new CudaComputePrivate(cudadev))
    {
    }

    CudaCompute::CudaCompute(CudaBlobAllocator& allocator)
        : cudadev(resolve_cuda_device(allocator.cudadev)), d(new CudaComputePrivate(cudadev))
    {
        d->status = d->borrow(allocator);
    }

    CudaCompute::~CudaCompute()
    {
        delete d;
    }

    int CudaComputePrivate::upload_converted(const Mat& src, CudaMat& dst, const Option& opt)
    {
        // 已符合存储要求的 pack1 输入直接走异步复制
        if (src.elempack == 1 && (src.elemsize != 4u || (!opt.use_bf16_storage && !opt.use_fp16_storage)))
            return upload(src, dst, opt);

        if (!src.data || src.n != 1 || !valid_cuda_copy_layout(src) || src.elempack <= 0
            || src.elemsize % src.elempack != 0 || (size_t)src.w > (size_t)INT_MAX / src.h / src.d / src.c / src.elempack)
        {
            NCNN_LOGE("invalid CUDA upload shape or packing");
            return -1;
        }

        // CudaMat 当前采用 pack1，先解包再按标量精度上传
        Mat unpacked;
        if (src.elempack > 1)
        {
            convert_packing(src, unpacked, 1, opt);
            if (unpacked.empty() || unpacked.elempack != 1)
            {
                NCNN_LOGE("CUDA upload unpacking failed");
                return -100;
            }
        }

        // 与 Vulkan 独显路径一致，在主机端转换以减少传输量
        const Mat& src_pack1 = src.elempack > 1 ? unpacked : src;
        if (src_pack1.elemsize == 4u && (opt.use_bf16_storage || opt.use_fp16_storage))
        {
            Mat src_fp16;
            if (opt.use_bf16_storage)
                cast_float32_to_bfloat16(src_pack1, src_fp16, opt);
            else
                cast_float32_to_float16(src_pack1, src_fp16, opt);

            if (src_fp16.empty() || src_fp16.elemsize != 2u)
            {
                NCNN_LOGE("CUDA upload precision conversion failed");
                return -100;
            }

            return upload(src_fp16, dst, opt);
        }

        return upload(src_pack1, dst, opt);
    }

    void CudaCompute::record_upload(const Mat& src, CudaMat& dst, const Option& opt)
    {
        if (d->graph && d->graph->contains(dst))
        {
            record_upload_into(src, dst, opt);
            return;
        }

        CudaMat uploaded;
        if (d->status == 0)
            d->status = d->upload_converted(src, uploaded, opt);

        if (d->status != 0)
            dst.release();
        else
            dst = std::move(uploaded);
    }

    int CudaCompute::record_upload_into(const Mat& src, CudaMat& dst, const Option& opt)
    {
        if (d->status != 0)
            return d->status;
        if (dst.empty())
        {
            NCNN_LOGE("CUDA upload destination is not allocated");
            d->status = -1;
            return d->status;
        }

        d->status = d->upload_converted(src, dst, opt);
        return d->status;
    }

    void CudaCompute::record_download(const CudaMat& src, Mat& dst, const Option& opt)
    {
        Mat downloaded;
        if (d->status == 0)
            d->status = d->download(src, downloaded, opt);

        if (d->status != 0)
            dst.release();
        else
            dst = downloaded;
    }

    void CudaCompute::record_clone(const Mat& src, CudaMat& dst, const Option& opt)
    {
        CudaMat uploaded;
        if (d->status == 0)
            d->status = d->upload(src, uploaded, opt);

        if (d->status != 0)
            dst.release();
        else
            dst = uploaded;
    }

    void CudaCompute::record_clone(const CudaMat& src, Mat& dst, const Option& opt)
    {
        // 原样复制保留源张量的位模式
        Option opt_clone = opt;
        opt_clone.use_bf16_storage = false;
        opt_clone.use_fp16_storage = false;
        record_download(src, dst, opt_clone);
    }

    void CudaCompute::record_clone(const CudaMat& src, CudaMat& dst, const Option& opt)
    {
        // 先创建独立目标，避免 src 和 dst 指向同一个对象时提前释放源数据
        CudaMat cloned;
        if (d->status == 0)
            d->status = d->clone(src, cloned, opt);

        if (d->status != 0)
            dst.release();
        else
            dst = cloned;
    }

    int CudaCompute::submit(const CudaMat* const* blobs, size_t count, const std::function<int(cudaStream_t)>& enqueue)
    {
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (capture)
        {
            // 录制已独占本流，重放时再与外部使用者交接。只允许图绑定及工作区内的张量。
            if (capture->cmd != d || !enqueue || (count && !blobs))
            {
                CudaCaptureScope::reject();
                return -1;
            }
            if (d->status != 0)
                return d->status;
            for (size_t i = 0; i < count; i++)
            {
                const CudaMat* blob = blobs[i];
                if (!blob || blob->empty())
                    continue;
                if (!d->owns_graph_buffer(*blob))
                {
                    CudaCaptureScope::reject();
                    return -1;
                }
            }
            const int ret = enqueue(d->stream);
            if (ret != 0)
                d->status = ret;
            return d->status;
        }
        ScopedCudaDevice scope;
        if (scope.select(d->cudadev) != 0)
            return -1;
        if (d->status == 0)
            d->status = d->init();
        if (d->status == 0)
            d->status = d->submit(blobs, count, enqueue);
        return d->status;
    }

    int CudaCompute::submit(const CudaMat& blob, const std::function<int(cudaStream_t)>& enqueue)
    {
        const CudaMat* blobs[] = {&blob};
        return submit(blobs, 1, enqueue);
    }

    int CudaCompute::wait_for(const CudaMat& blob)
    {
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (capture)
        {
            // 同一份图内重复提取已经计算的输出不需要事件，也不能再次锁定录制流。
            if (d->owns_graph_buffer(blob))
                return d->status;
            CudaCaptureScope::reject();
            return -1;
        }
        if (d->status != 0)
            return d->status;
        if (!CudaComputePrivate::tracks_events(blob) && d->stream && blob.allocator == d->blob_allocator && !blob.empty())
        {
            // 正在借用本流显存的其他命令会在释放锁前插入完成事件。
            std::unique_lock<Mutex> guard = CudaComputePrivate::lock_source(blob);
            return 0;
        }

        // 外层提交已等待并持有锁，避免重复加锁或倒序锁定其他缓冲区。
        CudaAccessScope* active = CudaAccessScope::current;
        if (active)
        {
            if (active->cmd != d)
                return -1;
            const bool declared = CudaComputePrivate::tracks_events(blob) ? active->contains(blob.access) : active->contains_source(blob);
            return declared ? 0 : -1;
        }

        ScopedCudaDevice scope;
        if (scope.select(d->cudadev) != 0)
            return -1;
        d->status = d->init();
        if (d->status != 0)
            return d->status;

        if (!CudaComputePrivate::tracks_events(blob))
        {
            std::unique_lock<Mutex> guard = CudaComputePrivate::lock_source(blob);
            cudaStream_t producer = nullptr;
            d->status = d->prepare_source(blob, producer);
            if (d->status == 0 && blob.allocator != d->blob_allocator)
            {
                d->references.push_back(blob);
                d->pending = true;
            }
            return d->status;
        }

        MutexLockGuard guard(blob.access->lock);
        d->pending = true;
        d->status = blob.access->wait_for(d->cudadev, d->stream);
        if (d->status == 0 && d->accesses.insert(blob.access).second)
            blob.access->addref();
        return d->status;
    }

    int CudaCompute::wait_for_event(cudaEvent_t ready)
    {
        if (d->status != 0)
            return d->status;
        if (!ready)
            return -1;

        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (capture)
        {
            if (capture->cmd != d)
            {
                CudaCaptureScope::reject();
                return -1;
            }
            // 常规事件来自图外，直接等待会使当前录制失效。保留到 end_capture 后入队。
            if (std::find(capture->prerequisites.begin(), capture->prerequisites.end(), ready) == capture->prerequisites.end())
                capture->prerequisites.push_back(ready);
            return 0;
        }

        if (!d->stream)
        {
            d->status = d->init();
            if (d->status != 0)
                return d->status;
        }
        const cudaError_t ret = cudaStreamWaitEvent(d->stream, ready, 0);
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("CUDA stream event wait failed: %s", cudaGetErrorString(ret));
            d->status = -1;
            return -1;
        }
        d->pending = true;
        return 0;
    }

    int CudaCompute::record_graph(const CudaMat* const* bindings, size_t count, const std::function<int(cudaStream_t)>& record)
    {
        return record_graph(bindings, count, 0, record);
    }

    CudaCompute::Batch::Batch()
        : required(0)
    {
    }

    CudaCompute::Batch::~Batch() = default;

    bool CudaCompute::can_batch() const
    {
        // 手动图和提交回调自行管理边界，避免嵌套录制。
        if (d->status || !d->stream || d->graph || CudaCaptureScope::current || CudaAccessScope::current)
            return false;

        cudaStreamCaptureStatus status;
        const cudaError_t err = cudaStreamIsCapturing(d->stream, &status);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("CUDA batch capture query failed: %s", cudaGetErrorString(err));
            d->status = -1;
            return false;
        }
        return status == cudaStreamCaptureStatusNone;
    }

    std::shared_ptr<CudaBatchCache>* CudaCompute::borrowed_batch_cache() const
    {
        return d->borrowed ? &d->borrowed_batches : nullptr;
    }

    int CudaCompute::record_clone_into(const CudaMat& src, CudaMat& dst, const Option& opt)
    {
        if (d->status == 0)
            d->status = d->clone(src, dst, opt);
        return d->status;
    }

    bool CudaCompute::defer_initialization(const std::function<int()>& initialize)
    {
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (!capture || capture->cmd != d || !capture->batch || !initialize)
            return false;
        capture->batch->initializers.push_back(initialize);
        return true;
    }

    bool CudaCompute::writable(const CudaMat& blob) const
    {
        if (!blob.refcount)
            return false;
        const int refs = NCNN_XADD(blob.refcount, 0);
        if (refs == 1)
            return true;

        // 自动图的私有输入有两个固定持有者（计划与图绑定）。只有恰好一个
        // 活跃视图时才能原地写入。Split 的其他分支和手动图仍遵守写时复制。
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (refs != 3 || !capture || capture->cmd != d || !capture->batch)
            return false;
        for (size_t i = 0; i < capture->batch->modified.size(); ++i)
        {
            if (capture->recording.bindings[i].refcount == blob.refcount)
            {
                capture->batch->modified[i] = 1;
                return true;
            }
        }
        return false;
    }

    int CudaCompute::record_batch(Batch& batch, std::vector<CudaMat>& inputs, size_t& capacity, const std::function<int(cudaStream_t)>& forward)
    {
        batch.required = 0;
        batch.initializers.clear();
        batch.modified.assign(inputs.size(), 0);
        std::vector<const CudaMat*> bindings;
        bindings.reserve(inputs.size());
        for (CudaMat& input : inputs)
        {
            if (!input.refcount || NCNN_XADD(input.refcount, 0) != 1)
                return BatchDirect;
            if (d->retain_graph_storage(input) != 0)
                return -100;
            bindings.push_back(&input);
        }
        const int ret = record_graph_impl(bindings.data(), bindings.size(), capacity, forward, &batch);
        // 纯原地计算或仅共享视图时，图只需要私有输入。丢弃从未使用的预留显存。
        if (ret == 0 && capacity && !batch.graph->workspace_used && !inputs.empty())
        {
            batch.graph->bindings.pop_back();
            capacity = 0;
        }
        if (ret != BatchRetry)
            return ret;

        // 首次使用的持久权重必须在 capture 之外生成并发布。试录不运行任何推理节点。
        for (const auto& initialize : batch.initializers)
        {
            const int init_ret = initialize();
            if (init_ret != 0)
                return init_ret;
        }
        batch.initializers.clear();
        return BatchRetry;
    }

    int CudaCompute::replay_batch(const Batch& batch)
    {
        return d->launch_graph(batch.graph.get());
    }

    int CudaCompute::record_graph(const CudaMat* const* bindings, size_t count, size_t workspace_bytes, const std::function<int(cudaStream_t)>& record)
    {
        return record_graph_impl(bindings, count, workspace_bytes, record, nullptr);
    }

    int CudaCompute::record_graph_impl(const CudaMat* const* bindings, size_t count, size_t workspace_bytes, const std::function<int(cudaStream_t)>& record, Batch* batch)
    {
        if (d->status != 0)
            return d->status;
        const bool workspace_only = batch && !count && workspace_bytes;
        if (CudaCaptureScope::reject() || CudaAccessScope::current || !record || (!workspace_only && (!bindings || !count)) || d->graph || workspace_bytes > INT_MAX - 255u)
            return -1;

        ScopedCudaDevice scope;
        if (scope.select(d->cudadev) != 0 || d->init() != 0)
            return -1;

        std::unique_ptr<CudaRecordedGraph> graph(new CudaRecordedGraph);
        graph->bindings.reserve(count + (workspace_bytes != 0));
        for (size_t i = 0; i < count; i++)
        {
            const CudaMat* blob = bindings[i];
            if (!blob || blob->empty() || !blob->refcount || blob->allocator != d->blob_allocator
                || !valid_cuda_copy_layout(*blob) || (blob->cstep * (blob->c - 1) + (size_t)blob->w * blob->h * blob->d) * blob->elemsize > blob->alloc_bytes)
            {
                NCNN_LOGE("CUDA graph binding %zu is not owned by this command stream", i);
                return -1;
            }
            graph->bindings.push_back(*blob);
        }

        CudaMat* workspace = nullptr;
        if (workspace_bytes)
        {
            d->pending = true;
            const cudaError_t previous = batch ? cudaPeekAtLastError() : cudaSuccess;
            graph->bindings.emplace_back((int)workspace_bytes, (size_t)1u, d->blob_allocator);
            workspace = &graph->bindings.back();
            if (workspace->empty())
            {
                // 申请可选的常驻工作区失败时保留原来的逐层分配路径。
                if (batch && previous == cudaSuccess && cudaPeekAtLastError() == cudaErrorMemoryAllocation)
                {
                    cudaGetLastError();
                    return CudaCompute::BatchDirect;
                }
                return -100;
            }
            if (d->retain_graph_storage(*workspace) != 0)
                return -100;
        }

        // 跨流读写会在本流记录事件。若它们在录制期间入队，消费流也会被卷入图中。
        // 仅在 begin/end 之间独占本流的提交锁，图实例化时已释放锁。
        std::unique_lock<Mutex> guard = CudaComputePrivate::lock_source(graph->bindings.front());
        CudaCaptureScope capture(d, *graph, workspace);
        capture.batch = batch;
        if (capture.begin() != 0)
            return -1;
        const int ret = record(d->stream);
        const int end_ret = capture.end();
        guard.unlock();
        if (batch && end_ret == 0 && batch->required && (d->status == 0 || d->status == -100))
        {
            // 录制中的 record_clone 也可能用尽工作区，不能污染后续重试。
            d->status = 0;
            return CudaCompute::BatchRetry;
        }
        if (ret != 0)
            return ret;
        if (d->status != 0)
            return d->status;
        if (end_ret != 0)
            return end_ret;
        if (batch && !batch->initializers.empty())
            return CudaCompute::BatchRetry;
        // 若估算显著高于实际峰值，在实例化前按测得的峰值重新分配一次。
        if (batch && capture.used && workspace_bytes - capture.used > std::max<size_t>(1u << 20, capture.used / 4))
        {
            batch->required = capture.used;
            return CudaCompute::BatchRetry;
        }

        // 同一可执行图固定在本命令流重放。图外的静态依赖只需排在第一次重放之前。
        for (cudaEvent_t ready : capture.prerequisites)
        {
            const int wait_ret = wait_for_event(ready);
            if (wait_ret != 0)
                return wait_ret;
        }

        const int create_ret = graph->instantiate(capture.graph, batch != nullptr);
        if (create_ret != 0)
            return create_ret;

        if (workspace && (!batch || capture.used || !count))
            workspace->access->retain_workspace(d->cudadev, workspace->alloc_bytes);
        graph->workspace_used = capture.used;
        if (batch)
            batch->graph = std::move(graph);
        else
            d->graph = std::move(graph);
        return 0;
    }

    bool CudaCompute::is_graph_binding(const CudaMat& blob) const
    {
        const CudaCaptureScope* capture = CudaCaptureScope::current;
        return capture && capture->cmd == d && capture->recording.contains(blob);
    }

    size_t CudaCompute::graph_workspace_used() const
    {
        return d->graph ? d->graph->workspace_used : 0;
    }

    int CudaComputePrivate::launch_graph(const CudaRecordedGraph* batch)
    {
        if (status != 0)
            return status;
        if (CudaCaptureScope::reject() || !batch || batch->bindings.front().allocator != blob_allocator || (CudaAccessScope::current && CudaAccessScope::current->cmd != this))
            return -1;

        ScopedCudaDevice scope;
        if (scope.select(cudadev) != 0)
            return -1;

        // 绑定张量均来自本流。等待其他主机线程在归还读写权后再启动图。
        std::unique_lock<Mutex> guard = CudaComputePrivate::lock_source(batch->bindings.front());
        const cudaError_t ret = cudaGraphLaunch(batch->executable, stream);
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("CUDA graph launch failed: %s", cudaGetErrorString(ret));
            status = -1;
            return status;
        }
        pending = true;
        return 0;
    }

    int CudaCompute::replay_graph()
    {
        return d->launch_graph(d->graph.get());
    }

    int CudaCompute::query(bool& complete)
    {
        return d->wait(&complete);
    }

    int CudaCompute::submit_and_wait()
    {
        return d->wait();
    }

    int CudaCompute::reset()
    {
        if (CudaCaptureScope::reject())
            return -1;
        // 保留计算流及其分配器，供后续的计算任务复用
        const int ret = d->wait();
        if (!d->pending)
        {
            d->graph.reset();
            d->status = 0;
        }
        return ret;
    }

    int CudaCompute::get_stream(cudaStream_t& stream)
    {
        stream = nullptr;
        if (CudaCaptureScope::current && CudaCaptureScope::current->cmd != d && CudaCaptureScope::reject())
            return -1;
        if (d->status != 0)
            return d->status;

        // 调用者的设备作用域必须覆盖后续 Kernel 启动，已借出的流也要检查当前设备
        if (d->stream)
        {
            int device_index = -1;
            const cudaError_t ret = cudaGetDevice(&device_index);
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("cudaGetDevice failed: %s", cudaGetErrorString(ret));
                d->status = -1;
            }
            else if (device_index != d->cudadev->info.device_index())
            {
                NCNN_LOGE("CUDA compute stream expected device %d, got %d", d->cudadev->info.device_index(), device_index);
                d->status = -1;
            }
        }
        else
        {
            d->status = d->init();
        }

        if (d->status != 0)
            return d->status;

        // 算子直接在该流上启动 Kernel，即使没有拷贝也需要等待
        stream = d->stream;
        d->pending = true;
        return 0;
    }

    int CudaCompute::get_cublas_handle(cublasHandle_t& handle, int math_mode)
    {
        handle = nullptr;
        CudaAllocator* allocator = blob_allocator();
        if (!allocator)
            return d->status ? d->status : -1;

        int ret = static_cast<CudaBlobAllocator*>(allocator)->get_cublas_handle(handle, math_mode);
        if (ret != 0)
            return ret;

        // 录制期间已持有该流的提交锁，临时工作区只在这段 capture 中生效。
        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (capture)
        {
            ret = capture->bind_cublas_workspace(handle);
            if (ret != 0)
                handle = nullptr;
        }
        return ret;
    }

    int CudaCompute::get_cublaslt_handle(cublasLtContext*& handle)
    {
        handle = nullptr;
        if (!blob_allocator())
            return d->status ? d->status : -1;
        return cudadev->get_cublaslt_handle(d->stream, handle);
    }

    int CudaCompute::get_cudnn_handle(cudnnContext*& handle)
    {
        handle = nullptr;
        CudaAllocator* allocator = blob_allocator();
        if (!allocator)
            return d->status ? d->status : -1;

        CudaCaptureScope* capture = CudaCaptureScope::current;
        if (capture && capture->cudnn_deferred)
            return 1;

        CudaBlobAllocator* blob = static_cast<CudaBlobAllocator*>(allocator);
        const int ret = blob->get_cudnn_handle(handle);
        if (ret == 1 && capture)
        {
            // All layers in this capture retry with the same stream's handle.
            capture->cudnn_deferred = defer_initialization([blob]() {
                cudnnContext* prepared;
                return blob->get_cudnn_handle(prepared);
            });
        }
        return ret;
    }

    int CudaCompute::prepare_cublas(bool standard, bool pedantic, bool gemm)
    {
        cublasHandle_t handle;
        cublasLtContext* lt;
        int ret = 0;
        if (standard)
            ret = get_cublas_handle(handle);
        if (ret == 0 && pedantic)
            ret = get_cublas_handle(handle, CUBLAS_PEDANTIC_MATH);
        if (ret == 0 && gemm)
            ret = get_cublas_handle(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
        if (ret == 0 && gemm)
            ret = get_cublaslt_handle(lt);
        return ret;
    }

    CudaAllocator* CudaCompute::blob_allocator() const
    {
        if (CudaCaptureScope::current && CudaCaptureScope::current->cmd != d && CudaCaptureScope::reject())
            return nullptr;
        if (d->status == 0 && !d->stream)
        {
            ScopedCudaDevice scope;
            d->status = scope.select(d->cudadev);
            if (d->status == 0)
                d->status = d->init();
        }

        if (d->status != 0)
            return nullptr;

        // 调用方可能只分配显存，尚未通过 get_stream() 提交计算
        d->pending = true;
        return d->blob_allocator;
    }

    static int get_cuda_weight_upload_address(void* ptr, int device_index, void*& host_ptr)
    {
        cudaPointerAttributes attr = {};
        const cudaError_t ret = cudaPointerGetAttributes(&attr, ptr);
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("cudaPointerGetAttributes failed for CUDA weight: %s", cudaGetErrorString(ret));
            return -1;
        }

        if (attr.type == cudaMemoryTypeDevice && attr.device == device_index)
        {
            host_ptr = nullptr;
            return 0;
        }

        if (attr.type == cudaMemoryTypeHost && attr.hostPointer)
        {
            host_ptr = attr.hostPointer;
            return 0;
        }

#if CUDART_VERSION >= 11000
        if (attr.type == cudaMemoryTypeUnregistered)
        {
            host_ptr = ptr;
            return 0;
        }
#endif

        NCNN_LOGE("invalid CUDA weight destination on device %d", device_index);
        return -1;
    }

    static void copy_cuda_weight_channels(const Mat& src, void* dst, size_t dst_step, size_t channel_size)
    {
        copy_cuda_host_channels(dst, dst_step * src.elemsize, src.data, src.cstep * src.elemsize, channel_size * src.elemsize, src.c);
    }

    class CudaTransferPrivate
    {
    public:
        explicit CudaTransferPrivate(const CudaDevice* _cudadev);
        ~CudaTransferPrivate();

        int init();
        int upload(const Mat& src, CudaMat& dst, const Option& opt, bool flatten);
        int wait(bool* complete = nullptr);

        struct Upload
        {
            CudaMat staging;
            CudaMat destination;
        };

        const CudaDevice* const cudadev;
        cudaStream_t stream;
        uint64_t pending_upload_total;
        int status;

        CudaWeightStagingAllocator staging_allocator;
        std::shared_ptr<CudaWeightUpload> batch;
        std::vector<Upload> uploads;
    };

    CudaTransferPrivate::CudaTransferPrivate(const CudaDevice* _cudadev)
        : cudadev(_cudadev), stream(nullptr), pending_upload_total(0), status(0), staging_allocator(cudadev)
    {
    }

    CudaTransferPrivate::~CudaTransferPrivate()
    {
        wait();
        if (stream && pending_upload_total == 0)
            cudadev->reclaim_stream(stream);
    }

    int CudaTransferPrivate::init()
    {
        if (stream)
            return 0;

        stream = cudadev->acquire_stream();
        if (!stream)
        {
            NCNN_LOGE("failed to acquire CUDA weight upload stream");
            return -1;
        }

        return 0;
    }

    int CudaTransferPrivate::upload(const Mat& src, CudaMat& dst, const Option& opt, bool flatten)
    {
        if (CudaCaptureScope::reject() || CudaAccessScope::current)
            return -1;
        if (src.empty() || src.dims < 1 || src.dims > 4 || src.n != 1 || src.elempack != 1
            || src.w <= 0 || src.h <= 0 || src.d <= 0 || src.c <= 0 || !src.elemsize)
        {
            NCNN_LOGE("invalid CUDA weight shape or packing");
            return -1;
        }

        if ((size_t)src.w > (size_t)INT_MAX / src.h / src.d / src.c
            || src.cstep > (size_t)-1 / src.elemsize / src.c)
        {
            NCNN_LOGE("CUDA weight size overflow");
            return -1;
        }

        const size_t channel_size = (size_t)src.w * src.h * src.d;
        const size_t count = channel_size * src.c;
        if (src.cstep < channel_size || (src.dims < 4 && src.d != 1) || (src.dims < 3 && src.c != 1)
            || (src.dims == 1 && src.h != 1))
        {
            NCNN_LOGE("invalid CUDA weight layout");
            return -1;
        }

        // 先转换 FP32 权重，再按原有的 flatten 选项上传
        if (src.elemsize == 4u && (opt.use_bf16_storage || opt.use_fp16_storage))
        {
            Mat src_fp16;
            if (opt.use_bf16_storage)
                cast_float32_to_bfloat16(src, src_fp16, opt);
            else
                cast_float32_to_float16(src, src_fp16, opt);

            if (src_fp16.empty() || src_fp16.elemsize != 2u)
            {
                NCNN_LOGE("CUDA weight precision conversion failed");
                return -100;
            }

            return upload(src_fp16, dst, opt, flatten);
        }

        ScopedCudaDevice device_scope;
        if (device_scope.select(cudadev) != 0)
            return -1;

        CudaAllocator* allocator = opt.blob_cudaallocator;
        const int device_index = cudadev->info.device_index();
        if (allocator && (!allocator->cudadev || allocator->cudadev->info.device_index() != device_index))
        {
            NCNN_LOGE("CUDA weight allocator does not belong to device %d", device_index);
            return -1;
        }

        if (allocator && allocator->type != CudaAllocator::Weight)
        {
            NCNN_LOGE("CUDA weight upload requires a weight allocator");
            return -1;
        }

        if (flatten)
            dst.create((int)count, src.elemsize, allocator);
        else
            dst.create_like(src, allocator);

        if (dst.empty())
        {
            NCNN_LOGE("CUDA weight allocation failed on device %d", device_index);
            return -100;
        }

        void* host_ptr = nullptr;
        if (allocator && get_cuda_weight_upload_address(dst.gpu_data, device_index, host_ptr) != 0)
            return -1;

        if (host_ptr)
        {
            copy_cuda_weight_channels(src, host_ptr, flatten ? channel_size : dst.cstep, channel_size);
            return 0;
        }

        const size_t bytes = count * src.elemsize;
        if (bytes > UINT64_MAX - pending_upload_total)
        {
            NCNN_LOGE("CUDA pending upload size overflow");
            return -1;
        }

        if (init() != 0)
            return -1;

        uploads.push_back(Upload());
        Upload& upload = uploads.back();
        upload.staging.create((int)count, src.elemsize, &staging_allocator);
        if (upload.staging.empty())
        {
            uploads.pop_back();
            NCNN_LOGE("CUDA weight staging allocation failed for %zu bytes", bytes);
            return -100;
        }

        // 必须先绑定再浅拷贝。生产命令和提前消费权重的命令均持有这份存储。
        if (allocator)
        {
            if (!batch)
                batch = std::make_shared<CudaWeightUpload>(stream);
            dst.access = new (std::nothrow) CudaAccess(dst, device_index);
            if (!dst.access)
            {
                uploads.pop_back();
                return -100;
            }
            dst.access->upload = batch;
        }

        upload.destination = dst;
        void* staging_ptr = upload.staging.gpu_data;
        copy_cuda_weight_channels(src, staging_ptr, channel_size, channel_size);

        // 普通显存也可承接传输命令。发布前记录上传完成点，供另一条计算流异步等待。
        if (!allocator && dst.access->prepare(cudadev, stream) != 0)
        {
            uploads.pop_back();
            return -1;
        }

        cudaError_t ret;
        if (flatten || src.c == 1 || dst.cstep == channel_size)
        {
            ret = cudaMemcpyAsync(dst.gpu_data, staging_ptr, bytes, cudaMemcpyHostToDevice, stream);
        }
        else
        {
            const size_t channel_bytes = channel_size * src.elemsize;
            ret = cudaMemcpy2DAsync(dst.gpu_data, dst.cstep * dst.elemsize, staging_ptr, channel_bytes,
                                    channel_bytes, src.c, cudaMemcpyHostToDevice, stream);
        }

        if (ret != cudaSuccess)
        {
            uploads.pop_back();
            NCNN_LOGE("CUDA weight upload failed: %s", cudaGetErrorString(ret));
            return ret == cudaErrorMemoryAllocation ? -100 : -1;
        }

        pending_upload_total += bytes;
        return allocator ? 0 : dst.access->record(stream);
    }

    int CudaTransferPrivate::wait(bool* complete)
    {
        if (complete)
            *complete = pending_upload_total == 0;
        if (!pending_upload_total)
            return status;

        const cudaError_t ret = complete ? cudaStreamQuery(stream) : cudaStreamSynchronize(stream);
        if (complete && ret == cudaErrorNotReady)
            return status;
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("CUDA weight upload stream failed: %s", cudaGetErrorString(ret));
            if (status == 0)
                status = -1;
            return status;
        }

        pending_upload_total = 0;
        if (batch)
        {
            batch->complete();
            batch.reset();
        }
        uploads.clear();
        if (complete)
            *complete = true;

        return status;
    }

    CudaTransfer::CudaTransfer(const CudaDevice* _cudadev)
        : cudadev(resolve_cuda_device(_cudadev)), d(new CudaTransferPrivate(cudadev))
    {
    }

    CudaTransfer::~CudaTransfer()
    {
        delete d;
    }

    void CudaTransfer::record_upload(const Mat& src, CudaMat& dst, const Option& opt, bool flatten)
    {
        CudaMat uploaded;
        if (d->status == 0)
            d->status = d->upload(src, uploaded, opt, flatten);

        if (d->status != 0)
        {
            dst.release();
            return;
        }

        dst = uploaded;
    }

    int CudaTransfer::query(bool& complete)
    {
        return d->wait(&complete);
    }

    int CudaTransfer::submit_and_wait()
    {
        return d->wait();
    }

    int CudaTransfer::reset()
    {
        const int ret = d->wait();
        if (!d->pending_upload_total)
            d->status = 0;

        return ret;
    }

    uint64_t CudaTransfer::pending_upload_total() const
    {
        return d->pending_upload_total;
    }

}

#endif

#if NCNN_VULKAN

#include "option.h"
#include "pipeline.h"

namespace ncnn {

static inline bool is_deferred_buffer(const VkBufferMemory* memory)
{
    return memory && memory->storage_type != 0;
}

class VkComputeWeightAllocator : public VkBlobAllocator
{
public:
    explicit VkComputeWeightAllocator(const VulkanDevice* _vkdev)
        : VkBlobAllocator(_vkdev)
    {
    }

    using VkBlobAllocator::fastMalloc;

    virtual VkBufferMemory* fastMalloc(size_t size)
    {
        // mapped writes must not share a non-coherent atom with another allocation
        size_t alignment = std::max(vkdev->info.memory_map_alignment(), vkdev->info.non_coherent_atom_size());
        return VkBlobAllocator::fastMalloc(alignSize(size, alignment));
    }
};

class VkComputePrivate
{
public:
    VkComputePrivate(const VulkanDevice* _vkdev);
    ~VkComputePrivate();

    int init();

    int begin_command_buffer(VkCommandBuffer command_buffer);
    int end_command_buffer(VkCommandBuffer command_buffer);
    int end_compute_command_buffer();
    int reset_command_buffer(VkCommandBuffer command_buffer);
    int wait_fence(VkFence fence);

    int create_semaphores();
    void destroy_semaphores();
    void clear_image_blocks();
    void clear_descriptorsets();

    int resolve_weights(const std::vector<VkMat>& weights, std::vector<VkMat>& resolved);

    void flush_records();
    void clear_records(bool all);

    const VulkanDevice* vkdev;

    VkCommandPool compute_command_pool;
    VkCommandPool upload_command_pool;

    VkCommandBuffer compute_command_buffer;
    VkCommandBuffer upload_command_buffer;

    VkFence compute_command_fence;
    VkFence upload_command_fence;

    VkSemaphore compute_compute_semaphore;
    VkSemaphore upload_upload_semaphore;
    VkSemaphore compute_upload_semaphore;
    VkSemaphore upload_compute_semaphore;

    bool compute_compute_pending;
    bool upload_upload_pending;
    bool compute_upload_pending;
    bool upload_compute_pending;
    bool executing; // compute submission awaiting completion

    VkAllocator* local_weight_vkallocator;
    VkAllocator* local_staging_vkallocator;
    std::vector<VkMat> weight_staging_buffers;
    std::vector<VkMat> weight_buffers;

    std::vector<VkMat> upload_staging_buffers;
    std::vector<VkMat> download_post_buffers;
    std::vector<Mat> download_post_mats_fp16;
    std::vector<Mat> download_post_mats;

    std::vector<VkImageMemory*> image_blocks_to_destroy;

    // the good-old path for device without VK_KHR_push_descriptor
    std::vector<VkDescriptorPool> descriptor_pools;
    std::vector<VkDescriptorSet> descriptorsets;

    struct record
    {
        enum
        {
            TYPE_copy_buffer,
            TYPE_copy_image,
            TYPE_copy_buffer_to_image,
            TYPE_copy_image_to_buffer,
            TYPE_bind_pipeline,
            TYPE_bind_descriptorsets,
            TYPE_push_constants,
            TYPE_dispatch,
            TYPE_memory_barrers,
            TYPE_buffer_barrers,
            TYPE_image_barrers,

#if NCNN_BENCHMARK
            TYPE_write_timestamp,
#endif // NCNN_BENCHMARK

            TYPE_post_download,
            TYPE_post_cast_float16_to_float32,
            TYPE_post_cast_bfloat16_to_float32,
        };

        int type;

        union
        {
            struct
            {
                VkBuffer src;
                VkBuffer dst;
                uint32_t region_count;
                const VkBufferCopy* regions;
            } copy_buffer;
            struct
            {
                VkImage src;
                VkImageLayout src_layout;
                VkImage dst;
                VkImageLayout dst_layout;
                uint32_t region_count;
                const VkImageCopy* regions;
            } copy_image;
            struct
            {
                VkBuffer src;
                VkImage dst;
                VkImageLayout layout;
                uint32_t region_count;
                const VkBufferImageCopy* regions;
            } copy_buffer_to_image;
            struct
            {
                VkImage src;
                VkImageLayout layout;
                VkBuffer dst;
                uint32_t region_count;
                const VkBufferImageCopy* regions;
            } copy_image_to_buffer;

            struct
            {
                VkPipelineBindPoint bind_point;
                VkPipeline pipeline;
#if NCNN_COVERAGE
                VkPipelineLayout pipeline_layout;
#endif
            } bind_pipeline;
            struct
            {
                VkPipelineBindPoint bind_point;
                VkPipelineLayout pipeline_layout;
                uint32_t descriptorset_count;
                uint32_t descriptorset_offset;
            } bind_descriptorsets;
            struct
            {
                VkPipelineLayout pipeline_layout;
                VkShaderStageFlags stage_flags;
                uint32_t size;
                const void* values;
            } push_constants;

            struct
            {
                uint32_t group_count_x;
                uint32_t group_count_y;
                uint32_t group_count_z;
            } dispatch;

            struct
            {
                VkPipelineStageFlags src_stage;
                VkPipelineStageFlags dst_stage;
                uint32_t barrier_count;
                const VkMemoryBarrier* barriers;
            } memory_barrers;
            struct
            {
                VkPipelineStageFlags src_stage;
                VkPipelineStageFlags dst_stage;
                uint32_t barrier_count;
                const VkBufferMemoryBarrier* barriers;
            } buffer_barrers;
            struct
            {
                VkPipelineStageFlags src_stage;
                VkPipelineStageFlags dst_stage;
                uint32_t barrier_count;
                const VkImageMemoryBarrier* barriers;
            } image_barrers;

#if NCNN_BENCHMARK
            struct
            {
                uint32_t query;
            } write_timestamp;
#endif // NCNN_BENCHMARK

            struct
            {
                uint32_t download_post_buffer_mat_offset;
                uint32_t download_post_mat_fp16_offset;
            } post_download;
            struct
            {
                uint32_t download_post_mat_fp16_offset;
                uint32_t download_post_mat_offset;
                int num_threads;
            } post_cast_float16_to_float32;
            struct
            {
                uint32_t download_post_mat_bf16_offset;
                uint32_t download_post_mat_offset;
                int num_threads;
            } post_cast_bfloat16_to_float32;
        };
    };

    std::vector<record> delayed_records;

    uint64_t pending_dispatch_total;

#if NCNN_BENCHMARK
    uint32_t query_count;
    VkQueryPool query_pool;
#endif // NCNN_BENCHMARK
};

VkComputePrivate::VkComputePrivate(const VulkanDevice* _vkdev)
    : vkdev(_vkdev)
{
    compute_command_pool = 0;
    upload_command_pool = 0;

    compute_command_buffer = 0;
    upload_command_buffer = 0;

    compute_command_fence = 0;
    upload_command_fence = 0;

    compute_compute_semaphore = 0;
    upload_upload_semaphore = 0;
    compute_upload_semaphore = 0;
    upload_compute_semaphore = 0;

    compute_compute_pending = false;
    upload_upload_pending = false;
    compute_upload_pending = false;
    upload_compute_pending = false;
    executing = false;

    local_weight_vkallocator = 0;
    local_staging_vkallocator = 0;

    pending_dispatch_total = 0;

#if NCNN_BENCHMARK
    query_count = 0;
    query_pool = 0;
#endif // NCNN_BENCHMARK

    init();
}

VkComputePrivate::~VkComputePrivate()
{
    if (executing)
        wait_fence(compute_command_fence);
    if (upload_upload_pending)
        wait_fence(upload_command_fence);

#if NCNN_BENCHMARK
    if (query_pool)
    {
        // all submitted commands that refer to queryPool must have completed execution
        vkResetCommandBuffer(compute_command_buffer, 0);

        vkDestroyQueryPool(vkdev->vkdevice(), query_pool, 0);
    }
#endif // NCNN_BENCHMARK

    vkFreeCommandBuffers(vkdev->vkdevice(), upload_command_pool, 1, &upload_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), upload_command_pool, 0);

    vkFreeCommandBuffers(vkdev->vkdevice(), compute_command_pool, 1, &compute_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), compute_command_pool, 0);

    vkDestroyFence(vkdev->vkdevice(), compute_command_fence, 0);
    vkDestroyFence(vkdev->vkdevice(), upload_command_fence, 0);

    destroy_semaphores();

    clear_records(true);
    weight_buffers.clear();
    weight_staging_buffers.clear();
    delete local_weight_vkallocator;
    delete local_staging_vkallocator;

    clear_image_blocks();
    clear_descriptorsets();
}

int VkComputePrivate::init()
{
    local_weight_vkallocator = new VkComputeWeightAllocator(vkdev);
    local_staging_vkallocator = new VkWeightStagingAllocator(vkdev);

    // compute_command_pool
    {
        VkCommandPoolCreateInfo commandPoolCreateInfo;
        commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commandPoolCreateInfo.pNext = 0;
        commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commandPoolCreateInfo.queueFamilyIndex = vkdev->info.compute_queue_family_index();

        VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &compute_command_pool);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateCommandPool failed %d", ret);
            return -1;
        }
    }

    // upload_command_pool
    {
        VkCommandPoolCreateInfo commandPoolCreateInfo;
        commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commandPoolCreateInfo.pNext = 0;
        commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commandPoolCreateInfo.queueFamilyIndex = vkdev->info.transfer_queue_family_index();

        VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &upload_command_pool);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateCommandPool failed %d", ret);
            return -1;
        }
    }

    // compute_command_buffer
    {
        VkCommandBufferAllocateInfo commandBufferAllocateInfo;
        commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandBufferAllocateInfo.pNext = 0;
        commandBufferAllocateInfo.commandPool = compute_command_pool;
        commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandBufferAllocateInfo.commandBufferCount = 1;

        VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &compute_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
            return -1;
        }
    }

    // upload_command_buffer
    {
        VkCommandBufferAllocateInfo commandBufferAllocateInfo;
        commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandBufferAllocateInfo.pNext = 0;
        commandBufferAllocateInfo.commandPool = upload_command_pool;
        commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandBufferAllocateInfo.commandBufferCount = 1;

        VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &upload_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
            return -1;
        }
    }

    // begin compute command buffer
    {
        begin_command_buffer(compute_command_buffer);
    }

    // compute_command_fence
    {
        VkFenceCreateInfo fenceCreateInfo;
        fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceCreateInfo.pNext = 0;
        fenceCreateInfo.flags = 0;

        VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateFence failed %d", ret);
            return -1;
        }
    }

    // upload_command_fence
    {
        VkFenceCreateInfo fenceCreateInfo;
        fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceCreateInfo.pNext = 0;
        fenceCreateInfo.flags = 0;

        VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &upload_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateFence failed %d", ret);
            return -1;
        }
    }

    if (create_semaphores() != 0)
        return -1;

    return 0;
}

int VkComputePrivate::begin_command_buffer(VkCommandBuffer command_buffer)
{
    VkCommandBufferBeginInfo commandBufferBeginInfo;
    commandBufferBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    commandBufferBeginInfo.pNext = 0;
    commandBufferBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    commandBufferBeginInfo.pInheritanceInfo = 0;

    VkResult ret = vkBeginCommandBuffer(command_buffer, &commandBufferBeginInfo);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkBeginCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::end_command_buffer(VkCommandBuffer command_buffer)
{
    VkResult ret = vkEndCommandBuffer(command_buffer);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::end_compute_command_buffer()
{
#if NCNN_COVERAGE
    vkdev->record_shader_coverage_barrier(compute_command_buffer);
#endif
    return end_command_buffer(compute_command_buffer);
}

int VkComputePrivate::reset_command_buffer(VkCommandBuffer command_buffer)
{
    VkResult ret = vkResetCommandBuffer(command_buffer, 0);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::wait_fence(VkFence fence)
{
    VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &fence, VK_TRUE, (uint64_t)-1);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkWaitForFences failed %d", ret);
        return -1;
    }

    return 0;
}

int VkComputePrivate::create_semaphores()
{
    VkSemaphore* semaphores[4] = {
        &compute_compute_semaphore,
        &upload_upload_semaphore,
        &compute_upload_semaphore,
        &upload_compute_semaphore
    };

    VkSemaphoreCreateInfo semaphoreCreateInfo;
    semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphoreCreateInfo.pNext = 0;
    semaphoreCreateInfo.flags = 0;

    for (int i = 0; i < 4; i++)
    {
        if (*semaphores[i])
            continue;

        VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, semaphores[i]);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateSemaphore failed %d", ret);
            return -1;
        }
    }

    return 0;
}

void VkComputePrivate::destroy_semaphores()
{
    vkDestroySemaphore(vkdev->vkdevice(), compute_compute_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), upload_upload_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), compute_upload_semaphore, 0);
    vkDestroySemaphore(vkdev->vkdevice(), upload_compute_semaphore, 0);

    compute_compute_semaphore = 0;
    upload_upload_semaphore = 0;
    compute_upload_semaphore = 0;
    upload_compute_semaphore = 0;

    compute_compute_pending = false;
    upload_upload_pending = false;
    compute_upload_pending = false;
    upload_compute_pending = false;
}

void VkComputePrivate::clear_image_blocks()
{
    for (size_t i = 0; i < image_blocks_to_destroy.size(); i++)
    {
        VkImageMemory* ptr = image_blocks_to_destroy[i];

        int old_command_refcount = NCNN_XADD(&ptr->command_refcount, -1);
        if (ptr->refcount == 0 && old_command_refcount == 1)
        {
            // no userspace reference and we are the last command reference
            vkDestroyImageView(vkdev->vkdevice(), ptr->imageview, 0);
            vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);

            delete ptr;
        }
        else
        {
            // reference exists in user code or other command
        }
    }
    image_blocks_to_destroy.clear();
}

void VkComputePrivate::clear_descriptorsets()
{
    if (!vkdev->info.support_VK_KHR_push_descriptor())
    {
        for (size_t i = 0; i < descriptorsets.size(); i++)
        {
            vkFreeDescriptorSets(vkdev->vkdevice(), descriptor_pools[i], 1, &descriptorsets[i]);
            vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pools[i], 0);
        }
        descriptor_pools.clear();
        descriptorsets.clear();
    }
}

int VkComputePrivate::resolve_weights(const std::vector<VkMat>& weights, std::vector<VkMat>& resolved)
{
    // ordinary buffers pass through
    resolved = weights;

    // the preceding upload completes before its command buffer and staging are reused
    if (upload_upload_pending)
    {
        if (wait_fence(upload_command_fence) != 0)
            return -1;
    }
    if (reset_command_buffer(upload_command_buffer) != 0)
        return -1;
    weight_staging_buffers.clear();

    // allocate the whole group before submitting the preceding compute,
    // so that an allocation failure leaves the compute command buffer recording
    // free ranges were released after the compute that read them completed,
    // and the preceding group is still retained, so the two groups cannot overlap
    std::vector<VkMat> staging_buffers(weights.size());
    for (size_t i = 0; i < weights.size(); i++)
    {
        const VkMat& src = weights[i];
        if (!is_deferred_buffer(src.data))
            continue;

        // create dst
        VkMat& dst = resolved[i];
        dst.create_like(src, local_weight_vkallocator);
        if (dst.empty())
            return -100;

        VkMat& dst_staging = staging_buffers[i];
        if (dst.allocator->mappable)
        {
            dst_staging = dst;
        }
        else if (src.data->storage_type >= 2)
        {
            dst_staging.create_like(dst, local_staging_vkallocator);
            if (dst_staging.empty())
                return -100;
        }
        else
        {
            dst_staging = src;
        }
    }

    // submit preceding compute
    {
        // flush deferred records
        {
            if (!vkdev->info.support_VK_KHR_push_descriptor())
            {
                flush_records();
            }
            clear_records(false);
        }

        // end command buffer
        {
            end_compute_command_buffer();
        }

        // reset fence
        {
            VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", ret);
                // discard the unsubmitted commands and continue recording
                begin_command_buffer(compute_command_buffer);
                return -1;
            }
        }

        // acquire queue and reclaim on return
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of compute queue");
            begin_command_buffer(compute_command_buffer);
            return -1;
        }

        // submit compute
        {
            VkSemaphore waits[3];
            uint32_t wait_count = 0;
            if (compute_compute_pending)
                waits[wait_count++] = compute_compute_semaphore;
            if (upload_compute_pending)
                waits[wait_count++] = upload_compute_semaphore;
            // a group with only mapped host writes has no upload notification
            if (compute_upload_pending)
                waits[wait_count++] = compute_upload_semaphore;
            VkPipelineStageFlags wait_stages[3] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};
            VkSemaphore signals[2] = {compute_compute_semaphore, compute_upload_semaphore};

            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = wait_count;
            submitInfo.pWaitSemaphores = waits;
            submitInfo.pWaitDstStageMask = wait_stages;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &compute_command_buffer;
            submitInfo.signalSemaphoreCount = 2;
            submitInfo.pSignalSemaphores = signals;

            VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                begin_command_buffer(compute_command_buffer);
                return -1;
            }
        }

        vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);

        executing = true;
        compute_compute_pending = true;
        compute_upload_pending = true;
        upload_compute_pending = false;
    }

    // the allocator mapping capability selects the copy path for the whole group
    bool mappable = local_weight_vkallocator->mappable;

    VkAccessFlags upload_access = 0;
    VkPipelineStageFlags upload_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    uint32_t src_queue_family_index = VK_QUEUE_FAMILY_IGNORED;
    uint32_t dst_queue_family_index = VK_QUEUE_FAMILY_IGNORED;
    if (mappable)
    {
        upload_access = VK_ACCESS_HOST_WRITE_BIT;
        upload_stage = VK_PIPELINE_STAGE_HOST_BIT;
    }
    else if (!vkdev->info.unified_compute_transfer_queue())
    {
        src_queue_family_index = vkdev->info.transfer_queue_family_index();
        dst_queue_family_index = vkdev->info.compute_queue_family_index();
    }

    // record one upload command buffer for the whole group
    if (!mappable)
    {
        begin_command_buffer(upload_command_buffer);
    }

    std::vector<VkMat> weight_group;
    for (size_t i = 0; i < weights.size(); i++)
    {
        const VkMat& src = weights[i];
        if (!is_deferred_buffer(src.data))
            continue;

        const VkMat& dst = resolved[i];
        const VkMat& dst_staging = staging_buffers[i];

        size_t size = dst.buffer_capacity();

        // memcpy src to device or staging, overlapping the preceding compute
        if (dst_staging.data != src.data)
        {
            unsigned char* ptr = (unsigned char*)dst_staging.mapped_ptr();
            memcpy(ptr, src.mapped_ptr(), size);
            dst_staging.allocator->flush(dst_staging.data);

            // stash staging
            if (dst_staging.data != dst.data)
            {
                weight_staging_buffers.push_back(dst_staging);
            }
        }

        if (!mappable)
        {
            // barrier upload host-write to transfer-read
            {
                VkBufferMemoryBarrier barrier;
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.pNext = 0;
                barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = dst_staging.buffer();
                barrier.offset = dst_staging.buffer_offset();
                barrier.size = size;

                vkCmdPipelineBarrier(upload_command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, 0, 1, &barrier, 0, 0);
            }

            // overwrite the tensor range after its older compute has finished;
            // the upload queue acquires reused storage without preserving old contents
            {
                VkBufferCopy region;
                region.srcOffset = dst_staging.buffer_offset();
                region.dstOffset = dst.buffer_offset();
                region.size = size;

                vkCmdCopyBuffer(upload_command_buffer, dst_staging.buffer(), dst.buffer(), 1, &region);
            }

            // release uploaded weights from transfer to compute
            if (!vkdev->info.unified_compute_transfer_queue())
            {
                VkBufferMemoryBarrier barrier;
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.pNext = 0;
                barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = 0;
                barrier.srcQueueFamilyIndex = src_queue_family_index;
                barrier.dstQueueFamilyIndex = dst_queue_family_index;
                barrier.buffer = dst.buffer();
                barrier.offset = dst.buffer_offset();
                barrier.size = size;

                vkCmdPipelineBarrier(upload_command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, 0, 1, &barrier, 0, 0);
            }
        }

        // mark resolved weight shader-readonly @ compute
        dst.data->access_flags = VK_ACCESS_SHADER_READ_BIT;
        dst.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        weight_group.push_back(dst);
    }

    // submit recorded uploads
    int upload_ret = 0;
    if (!mappable)
    {
        end_command_buffer(upload_command_buffer);

        // reset fence
        {
            VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", ret);
                upload_ret = -1;
            }
        }

        // acquire queue and reclaim on return
        VkQueue upload_queue = 0;
        if (upload_ret == 0)
        {
            upload_queue = vkdev->acquire_queue(vkdev->info.transfer_queue_family_index());
            if (upload_queue == 0)
            {
                NCNN_LOGE("out of weight transfer queue");
                upload_upload_pending = false;
                upload_ret = -1;
            }
        }

        // submit upload
        if (upload_ret == 0)
        {
            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSemaphore signals[2] = {upload_upload_semaphore, upload_compute_semaphore};

            VkSubmitInfo submits[2];
            submits[0].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submits[0].pNext = 0;
            submits[0].waitSemaphoreCount = upload_upload_pending ? 1 : 0;
            submits[0].pWaitSemaphores = &upload_upload_semaphore;
            submits[0].pWaitDstStageMask = &wait_stage;
            submits[0].commandBufferCount = 1;
            submits[0].pCommandBuffers = &upload_command_buffer;
            submits[0].signalSemaphoreCount = 0;
            submits[0].pSignalSemaphores = 0;

            // copies may overlap the preceding compute; notify once for the whole
            // group, after that compute has consumed the preceding ready signal
            submits[1] = submits[0];
            submits[1].waitSemaphoreCount = compute_upload_pending ? 1 : 0;
            submits[1].pWaitSemaphores = &compute_upload_semaphore;
            submits[1].commandBufferCount = 0;
            submits[1].pCommandBuffers = 0;
            submits[1].signalSemaphoreCount = 2;
            submits[1].pSignalSemaphores = signals;

            VkResult ret = vkQueueSubmit(upload_queue, 2, submits, upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                upload_upload_pending = false;
                upload_ret = -1;
            }
            else
            {
                upload_upload_pending = true;
                compute_upload_pending = false;
                upload_compute_pending = true;
            }

            vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), upload_queue);
        }
    }

    // wait before releasing the preceding weights and reusing the compute command buffer
    {
        if (wait_fence(compute_command_fence) != 0)
        {
            // retain both groups while submitted work may still be using them
            weight_buffers.insert(weight_buffers.end(), weight_group.begin(), weight_group.end());
            return -1;
        }
        executing = false;
    }

    // the preceding group was consumed by the completed compute,
    // and a group whose upload was not submitted has no pending use
    weight_buffers = weight_group;
    if (upload_ret != 0)
    {
        weight_buffers.clear();
        weight_staging_buffers.clear();
    }

    // reset and begin compute command buffer
    {
        reset_command_buffer(compute_command_buffer);
        begin_command_buffer(compute_command_buffer);
    }

    if (upload_ret != 0)
        return -1;

    // acquire the uploaded group @ compute
    // same-family GPU uploads are synchronized by the upload semaphore
    // mapped writes and queue-family transfers still need a buffer barrier
    if (mappable || !vkdev->info.unified_compute_transfer_queue())
    {
        int weight_count = (int)weight_group.size();

        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[weight_count];
        for (int i = 0; i < weight_count; i++)
        {
            const VkMat& weight = weight_group[i];

            barriers[i].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[i].pNext = 0;
            barriers[i].srcAccessMask = upload_access;
            barriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
            barriers[i].srcQueueFamilyIndex = src_queue_family_index;
            barriers[i].dstQueueFamilyIndex = dst_queue_family_index;
            barriers[i].buffer = weight.buffer();
            barriers[i].offset = weight.buffer_offset();
            barriers[i].size = weight.buffer_capacity();
        }

        VkPipelineStageFlags src_stage = upload_stage;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(compute_command_buffer, src_stage, dst_stage, 0, 0, 0, weight_count, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            record r;
            r.type = record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = weight_count;
            r.buffer_barrers.barriers = barriers;
            delayed_records.push_back(r);
        }
    }

    return 0;
}

void VkComputePrivate::flush_records()
{
    for (size_t i = 0; i < delayed_records.size(); i++)
    {
        const record& r = delayed_records[i];

        switch (r.type)
        {
        case record::TYPE_copy_buffer:
        {
            vkCmdCopyBuffer(compute_command_buffer, r.copy_buffer.src, r.copy_buffer.dst, r.copy_buffer.region_count, r.copy_buffer.regions);
            break;
        }
        case record::TYPE_copy_image:
        {
            vkCmdCopyImage(compute_command_buffer, r.copy_image.src, r.copy_image.src_layout, r.copy_image.dst, r.copy_image.dst_layout, r.copy_image.region_count, r.copy_image.regions);
            break;
        }
        case record::TYPE_copy_buffer_to_image:
        {
            vkCmdCopyBufferToImage(compute_command_buffer, r.copy_buffer_to_image.src, r.copy_buffer_to_image.dst, r.copy_buffer_to_image.layout, r.copy_buffer_to_image.region_count, r.copy_buffer_to_image.regions);
            break;
        }
        case record::TYPE_copy_image_to_buffer:
        {
            vkCmdCopyImageToBuffer(compute_command_buffer, r.copy_image_to_buffer.src, r.copy_image_to_buffer.layout, r.copy_image_to_buffer.dst, r.copy_image_to_buffer.region_count, r.copy_image_to_buffer.regions);
            break;
        }
        case record::TYPE_bind_pipeline:
        {
            vkCmdBindPipeline(compute_command_buffer, r.bind_pipeline.bind_point, r.bind_pipeline.pipeline);
#if NCNN_COVERAGE
            vkdev->bind_shader_coverage(compute_command_buffer, r.bind_pipeline.pipeline_layout);
#endif
            break;
        }
        case record::TYPE_bind_descriptorsets:
        {
            vkCmdBindDescriptorSets(compute_command_buffer, r.bind_descriptorsets.bind_point, r.bind_descriptorsets.pipeline_layout, 0, r.bind_descriptorsets.descriptorset_count, &descriptorsets[r.bind_descriptorsets.descriptorset_offset], 0, 0);
            break;
        }
        case record::TYPE_push_constants:
        {
            vkCmdPushConstants(compute_command_buffer, r.push_constants.pipeline_layout, r.push_constants.stage_flags, 0, r.push_constants.size, r.push_constants.values);
            break;
        }
        case record::TYPE_dispatch:
        {
            vkCmdDispatch(compute_command_buffer, r.dispatch.group_count_x, r.dispatch.group_count_y, r.dispatch.group_count_z);
            break;
        }
        case record::TYPE_memory_barrers:
        {
            vkCmdPipelineBarrier(compute_command_buffer, r.memory_barrers.src_stage, r.memory_barrers.dst_stage, 0, r.memory_barrers.barrier_count, r.memory_barrers.barriers, 0, 0, 0, 0);
            break;
        }
        case record::TYPE_buffer_barrers:
        {
            vkCmdPipelineBarrier(compute_command_buffer, r.buffer_barrers.src_stage, r.buffer_barrers.dst_stage, 0, 0, 0, r.buffer_barrers.barrier_count, r.buffer_barrers.barriers, 0, 0);
            break;
        }
        case record::TYPE_image_barrers:
        {
            vkCmdPipelineBarrier(compute_command_buffer, r.image_barrers.src_stage, r.image_barrers.dst_stage, 0, 0, 0, 0, 0, r.image_barrers.barrier_count, r.image_barrers.barriers);
            break;
        }
#if NCNN_BENCHMARK
        case record::TYPE_write_timestamp:
        {
            if (query_pool)
            {
                vkCmdWriteTimestamp(compute_command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, query_pool, r.write_timestamp.query);
            }
            break;
        }
#endif // NCNN_BENCHMARK
        case record::TYPE_post_download:
        case record::TYPE_post_cast_float16_to_float32:
        case record::TYPE_post_cast_bfloat16_to_float32:
        default:
            break;
        }
    }
}

void VkComputePrivate::clear_records(bool all)
{
    size_t remaining = 0;
    for (size_t i = 0; i < delayed_records.size(); i++)
    {
        const record& r = delayed_records[i];
        switch (r.type)
        {
        case record::TYPE_copy_buffer:
            delete[] r.copy_buffer.regions;
            break;
        case record::TYPE_copy_image:
            delete[] r.copy_image.regions;
            break;
        case record::TYPE_copy_buffer_to_image:
            delete[] r.copy_buffer_to_image.regions;
            break;
        case record::TYPE_copy_image_to_buffer:
            delete[] r.copy_image_to_buffer.regions;
            break;
        case record::TYPE_push_constants:
            delete[](const unsigned char*) r.push_constants.values;
            break;
        case record::TYPE_memory_barrers:
            delete[] r.memory_barrers.barriers;
            break;
        case record::TYPE_buffer_barrers:
            delete[] r.buffer_barrers.barriers;
            break;
        case record::TYPE_image_barrers:
            delete[] r.image_barrers.barriers;
            break;
        default:
            break;
        }
        if (!all && (r.type == record::TYPE_post_download || r.type == record::TYPE_post_cast_float16_to_float32 || r.type == record::TYPE_post_cast_bfloat16_to_float32))
            delayed_records[remaining++] = r;
    }
    delayed_records.resize(remaining);
}

VkCompute::VkCompute(const VulkanDevice* _vkdev)
    : vkdev(_vkdev), d(new VkComputePrivate(_vkdev))
{
}

VkCompute::~VkCompute()
{
    delete d;
}

void VkCompute::record_upload(const Mat& src, VkMat& dst, const Option& opt)
{
    // NCNN_LOGE("record_upload buffer");

    Mat src_fp16;
    if (src.elemsize == src.elempack * 4u)
    {
        // cpu cast to fp16 (discrete gpu)
        if (vkdev->info.type() == 0 && (opt.use_bf16_storage || opt.use_bf16_packed))
        {
            ncnn::cast_float32_to_bfloat16(src, src_fp16, opt);
        }
        else if (vkdev->info.type() == 0 && (opt.use_fp16_storage || opt.use_fp16_packed))
        {
            ncnn::cast_float32_to_float16(src, src_fp16, opt);
        }
        else
        {
            src_fp16 = src;
        }
    }
    else
    {
        src_fp16 = src;
    }

    // vkdev->convert_packing only handles elempack=1/4
    if (src_fp16.elempack > 4)
    {
        Mat src_fp16_pack4;
        ncnn::convert_packing(src_fp16, src_fp16_pack4, 4, opt);
        src_fp16 = src_fp16_pack4;
    }

    // upload
    VkMat dst_staging;
    dst_staging.create_like(src_fp16, opt.staging_vkallocator);
    if (dst_staging.empty())
        return;

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);

    //     NCNN_LOGE("upload_staging_buffer %p  ->   %p +%d ~%d", src_fp16.data, dst_staging.buffer(), dst_staging.buffer_offset(), dst_staging.buffer_capacity());

    // memcpy src to device
    for (int b = 0; b < src_fp16.n; b++)
    {
        const Mat src_b = src_fp16.batch(b);
        VkMat staging_b = dst_staging.batch(b);
        memcpy(staging_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
    }
    dst_staging.allocator->flush(dst_staging.data);

    // mark device host-write @ null
    dst_staging.data->access_flags = VK_ACCESS_HOST_WRITE_BIT;
    dst_staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;

    // resolve dst_elempack
    int dims = src_fp16.dims;
    int elemcount = 0;
    if (dims == 1) elemcount = src_fp16.elempack * src_fp16.w;
    if (dims == 2) elemcount = src_fp16.elempack * src_fp16.h;
    if (dims == 3 || dims == 4) elemcount = src_fp16.elempack * src_fp16.c;

    int dst_elempack = elemcount % 4 == 0 ? 4 : 1;

    // gpu cast to fp16 on the fly (integrated gpu)
    int cast_type_to = 0;
    if (vkdev->info.type() != 0)
    {
        if (opt.use_bf16_storage || opt.use_bf16_packed)
            cast_type_to = 5;
        else if (opt.use_fp16_storage || opt.use_fp16_packed)
            cast_type_to = 2;
        else
            cast_type_to = 1;
    }
    vkdev->convert_packing(dst_staging, dst, dst_elempack, cast_type_to, *this, opt);
}

void VkCompute::record_download(const VkMat& src, Mat& dst, const Option& opt)
{
    // NCNN_LOGE("record_download buffer");

    // resolve dst_elempack
    int dims = src.dims;
    int elemcount = 0;
    if (dims == 1) elemcount = src.elempack * src.w;
    if (dims == 2) elemcount = src.elempack * src.h;
    if (dims == 3 || dims == 4) elemcount = src.elempack * src.c;

    int dst_elempack = 1;
    if (opt.use_packing_layout)
        dst_elempack = elemcount % 4 == 0 ? 4 : 1;
    else
        dst_elempack = 1;

    // gpu cast to fp32 on the fly (integrated gpu)
    Option opt_staging = opt;
    if (!opt_staging.blob_vkallocator->mappable || !opt_staging.blob_vkallocator->cached)
    {
        // On an integrated gpu the blob allocator prefers DEVICE_LOCAL|HOST_VISIBLE
        // "unified" memory, which is mappable but WRITE-COMBINED, not HOST_CACHED.
        // Uploading to it is fast, but memcpy'ing OUT of it is uncached-read slow --
        // measured 0.33 GB/s against 10.3 GB/s for upload on Radeon 8060S. Route the
        // download through the staging allocator, which requests HOST_CACHED.
        opt_staging.blob_vkallocator = opt.staging_vkallocator;
    }
    int cast_type_to = 0;
    if (vkdev->info.type() != 0)
    {
        cast_type_to = 1;
    }

    if (src.elemsize == src.elempack * 1u)
    {
        cast_type_to = 4;
    }

    VkMat dst_staging;
    vkdev->convert_packing(src, dst_staging, dst_elempack, cast_type_to, *this, opt_staging);

    // barrier device any @ compute to host-read @ compute
    if (dst_staging.data->access_flags & VK_ACCESS_HOST_WRITE_BIT || dst_staging.data->stage_flags != VK_PIPELINE_STAGE_HOST_BIT)
    {
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = dst_staging.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = dst_staging.buffer();
        barriers[0].offset = dst_staging.data->offset;
        barriers[0].size = dst_staging.data->capacity;

        VkPipelineStageFlags src_stage = dst_staging.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_HOST_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device host-read @ any
        dst_staging.data->access_flags = VK_ACCESS_HOST_READ_BIT;
        dst_staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    }

    // create dst
    Mat dst_fp16;
    dst_fp16.create_like(dst_staging, opt.blob_allocator);
    if (dst_fp16.empty())
        return;

    // download
    d->download_post_buffers.push_back(dst_staging);
    d->download_post_mats_fp16.push_back(dst_fp16);

    // post memcpy device to dst
    {
        VkComputePrivate::record r;
        r.type = VkComputePrivate::record::TYPE_post_download;
        r.post_download.download_post_buffer_mat_offset = d->download_post_buffers.size() - 1;
        r.post_download.download_post_mat_fp16_offset = d->download_post_mats_fp16.size() - 1;
        d->delayed_records.push_back(r);
    }

    // cast to fp32 (discrete gpu)
    if (dst_fp16.elemsize == dst_fp16.elempack * 2u)
    {
        if (vkdev->info.type() == 0 && (opt.use_bf16_storage || opt.use_bf16_packed))
        {
            int dims = dst_fp16.dims;
            if (dims == 1)
                dst.create(dst_fp16.w, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 2)
                dst.create(dst_fp16.w, dst_fp16.h, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 3)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 4)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.d, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);

            d->download_post_mats.push_back(dst);

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_post_cast_bfloat16_to_float32;
            r.post_cast_bfloat16_to_float32.download_post_mat_bf16_offset = d->download_post_mats_fp16.size() - 1;
            r.post_cast_bfloat16_to_float32.download_post_mat_offset = d->download_post_mats.size() - 1;
            r.post_cast_bfloat16_to_float32.num_threads = opt.num_threads;
            d->delayed_records.push_back(r);
        }
        else if (vkdev->info.type() == 0 && (opt.use_fp16_storage || opt.use_fp16_packed))
        {
            int dims = dst_fp16.dims;
            if (dims == 1)
                dst.create(dst_fp16.w, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 2)
                dst.create(dst_fp16.w, dst_fp16.h, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 3)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);
            if (dims == 4)
                dst.create(dst_fp16.w, dst_fp16.h, dst_fp16.d, dst_fp16.c, (size_t)(dst_fp16.elempack * 4u), dst_fp16.elempack, dst_fp16.n, opt.blob_allocator);

            d->download_post_mats.push_back(dst);

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_post_cast_float16_to_float32;
            r.post_cast_float16_to_float32.download_post_mat_fp16_offset = d->download_post_mats_fp16.size() - 1;
            r.post_cast_float16_to_float32.download_post_mat_offset = d->download_post_mats.size() - 1;
            r.post_cast_float16_to_float32.num_threads = opt.num_threads;
            d->delayed_records.push_back(r);
        }
        else
        {
            dst = dst_fp16;
        }
    }
    else
    {
        dst = dst_fp16;
    }
}

void VkCompute::record_clone(const Mat& src, VkMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone host to buffer");

    // host to staging
    VkMat dst_staging;
    dst_staging.create_like(src, opt.staging_vkallocator);
    if (dst_staging.empty())
        return;

    // memcpy src to device
    for (int b = 0; b < src.n; b++)
    {
        const Mat src_b = src.batch(b);
        VkMat staging_b = dst_staging.batch(b);
        memcpy(staging_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
    }
    dst_staging.allocator->flush(dst_staging.data);

    // mark device host-write @ null
    dst_staging.data->access_flags = VK_ACCESS_HOST_WRITE_BIT;
    dst_staging.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;

    // staging to device
    record_clone(dst_staging, dst, opt);

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);
}

void VkCompute::record_clone(const Mat& src, VkImageMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone host to image");

    // host to staging
    VkMat dst_staging;
    Option opt_staging = opt;
    opt_staging.blob_vkallocator = opt.staging_vkallocator;
    record_clone(src, dst_staging, opt_staging);

    // staging to image
    record_clone(dst_staging, dst, opt);

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);
}

void VkCompute::record_clone(const VkMat& src, Mat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone buffer to host");

    if (!src.mapped_ptr() || is_deferred_buffer(src.data))
    {
        // device to staging
        VkMat src_staging;
        Option opt_staging = opt;
        opt_staging.blob_vkallocator = opt.staging_vkallocator;
        record_clone(src, src_staging, opt_staging);
        if (src_staging.empty())
        {
            dst.release();
            return;
        }

        // staging to host
        record_clone(src_staging, dst, opt);

        return;
    }

    // create dst
    dst.create_like(src, opt.blob_allocator);
    if (dst.empty())
        return;

    // barrier device any @ compute to host-read @ compute
    if (src.data->access_flags & VK_ACCESS_HOST_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_HOST_BIT)
    {
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_HOST_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = src.buffer();
        barriers[0].offset = src.data->offset;
        barriers[0].size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_HOST_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device host-read @ any
        src.data->access_flags = VK_ACCESS_HOST_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    }

    // stash download post buffer and mat
    d->download_post_buffers.push_back(src);
    d->download_post_mats_fp16.push_back(dst);

    // post memcpy device to dst
    {
        VkComputePrivate::record r;
        r.type = VkComputePrivate::record::TYPE_post_download;
        r.post_download.download_post_buffer_mat_offset = d->download_post_buffers.size() - 1;
        r.post_download.download_post_mat_fp16_offset = d->download_post_mats_fp16.size() - 1;
        d->delayed_records.push_back(r);
    }
}

void VkCompute::record_clone(const VkImageMat& src, Mat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone image to host");

    // image to staging
    VkMat src_staging;
    Option opt_staging = opt;
    opt_staging.blob_vkallocator = opt.staging_vkallocator;
    record_clone(src, src_staging, opt_staging);

    // staging to host
    record_clone(src_staging, dst, opt);
}

void VkCompute::record_clone(const VkMat& _src, VkMat& dst, const Option& opt)
{
    VkMat src = _src;

    if (is_deferred_buffer(_src.data))
    {
        // upload the weight into a temporary buffer
        std::vector<VkMat> weights(1, _src);
        std::vector<VkMat> resolved;
        if (d->resolve_weights(weights, resolved) != 0)
        {
            dst.release();
            return;
        }
        src = resolved[0];
    }

    //     NCNN_LOGE("record_clone buffer to buffer");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        // barrier device any @ compute to transfer-read @ compute
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = src.buffer();
        barriers[0].offset = src.data->offset;
        barriers[0].size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device transfer-read @ transfer
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    {
        // barrier device any @ any to transfer-write @ compute
        if (dst.data->access_flags)
        {
            VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
            barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[0].pNext = 0;
            barriers[0].srcAccessMask = dst.data->access_flags;
            barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].buffer = dst.buffer();
            barriers[0].offset = dst.data->offset;
            barriers[0].size = dst.data->capacity;

            VkPipelineStageFlags src_stage = dst.data->stage_flags;
            VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

            if (vkdev->info.support_VK_KHR_push_descriptor())
            {
                vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, barriers, 0, 0);
                delete[] barriers;
            }
            else
            {
                VkComputePrivate::record r;
                r.type = VkComputePrivate::record::TYPE_buffer_barrers;
                r.buffer_barrers.src_stage = src_stage;
                r.buffer_barrers.dst_stage = dst_stage;
                r.buffer_barrers.barrier_count = 1;
                r.buffer_barrers.barriers = barriers;
                d->delayed_records.push_back(r);
            }
        }

        // mark device transfer-write @ transfer
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record device to staging
    {
        VkBufferCopy* regions = new VkBufferCopy[1];
        regions[0].srcOffset = src.buffer_offset();
        regions[0].dstOffset = dst.buffer_offset();
        regions[0].size = std::min(src.buffer_capacity(), dst.buffer_capacity());

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdCopyBuffer(d->compute_command_buffer, src.buffer(), dst.buffer(), 1, regions);
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_buffer;
            r.copy_buffer.src = src.buffer();
            r.copy_buffer.dst = dst.buffer();
            r.copy_buffer.region_count = 1;
            r.copy_buffer.regions = regions;
            d->delayed_records.push_back(r);
        }
    }
}

void VkCompute::record_clone(const VkImageMat& src, VkImageMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone image to image");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    // image layout transform any @ any to transfer-src-optimal @ compute
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->image_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].oldLayout = src.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = src.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-src-optimal @ compute
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // image layout transform undefined @ any to transfer-dst-optimal @ compute
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = dst.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = dst.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-dst-optimal @ compute
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record device to staging
    {
        VkImageCopy* regions = new VkImageCopy[1];
        regions[0].srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[0].srcSubresource.mipLevel = 0;
        regions[0].srcSubresource.baseArrayLayer = 0;
        regions[0].srcSubresource.layerCount = 1;
        regions[0].srcOffset.x = 0;
        regions[0].srcOffset.y = 0;
        regions[0].srcOffset.z = 0;
        regions[0].dstSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        regions[0].dstSubresource.mipLevel = 0;
        regions[0].dstSubresource.baseArrayLayer = 0;
        regions[0].dstSubresource.layerCount = 1;
        regions[0].dstOffset.x = 0;
        regions[0].dstOffset.y = 0;
        regions[0].dstOffset.z = 0;
        regions[0].extent.width = src.data->width;
        regions[0].extent.height = src.data->height;
        regions[0].extent.depth = src.data->depth;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdCopyImage(d->compute_command_buffer, src.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, regions);
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_image;
            r.copy_image.src = src.image();
            r.copy_image.src_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            r.copy_image.dst = dst.image();
            r.copy_image.dst_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            r.copy_image.region_count = 1;
            r.copy_image.regions = regions;
            d->delayed_records.push_back(r);
        }
    }

    // image and imageview can not be destroyed until command execution ends
    NCNN_XADD(&src.data->command_refcount, 1);
    NCNN_XADD(&dst.data->command_refcount, 1);
    d->image_blocks_to_destroy.push_back(src.data);
    d->image_blocks_to_destroy.push_back(dst.data);
}

void VkCompute::record_clone(const VkMat& _src, VkImageMat& dst, const Option& opt)
{
    VkMat src = _src;

    if (is_deferred_buffer(_src.data))
    {
        // upload the weight into a temporary buffer
        std::vector<VkMat> weights(1, _src);
        std::vector<VkMat> resolved;
        if (d->resolve_weights(weights, resolved) != 0)
        {
            dst.release();
            return;
        }
        src = resolved[0];
    }

    //     NCNN_LOGE("record_clone buffer to image");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    // barrier device any @ any to transfer-read @ compute
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = src.buffer();
        barriers[0].offset = src.data->offset;
        barriers[0].size = src.data->capacity;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device transfer-read @ compute
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // image layout transform undefined @ any to transfer-dst-optimal @ compute
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = dst.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = dst.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = dst.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-dst-optimal @ compute
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record device to image
    {
        int region_count;
        VkBufferImageCopy* regions;
        if (dst.elemsize * dst.w * dst.h % 16 == 0)
        {
            region_count = 1;
            regions = new VkBufferImageCopy[1];
            regions[0].bufferOffset = src.buffer_offset();
            regions[0].bufferRowLength = 0;
            regions[0].bufferImageHeight = 0;
            regions[0].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            regions[0].imageSubresource.mipLevel = 0;
            regions[0].imageSubresource.baseArrayLayer = 0;
            regions[0].imageSubresource.layerCount = 1;
            regions[0].imageOffset.x = 0;
            regions[0].imageOffset.y = 0;
            regions[0].imageOffset.z = 0;
            regions[0].imageExtent.width = dst.data->width;
            regions[0].imageExtent.height = dst.data->height;
            regions[0].imageExtent.depth = dst.data->depth;
        }
        else
        {
            region_count = dst.c;
            regions = new VkBufferImageCopy[region_count];
            for (int i = 0; i < region_count; i++)
            {
                regions[i].bufferOffset = src.buffer_offset() + src.cstep * src.elemsize * i;
                regions[i].bufferRowLength = 0;
                regions[i].bufferImageHeight = 0;
                regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                regions[i].imageSubresource.mipLevel = 0;
                regions[i].imageSubresource.baseArrayLayer = 0;
                regions[i].imageSubresource.layerCount = 1;
                regions[i].imageOffset.x = 0;
                regions[i].imageOffset.y = 0;
                regions[i].imageOffset.z = i;
                regions[i].imageExtent.width = dst.data->width;
                regions[i].imageExtent.height = dst.data->height;
                regions[i].imageExtent.depth = 1;
            }
        }

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdCopyBufferToImage(d->compute_command_buffer, src.buffer(), dst.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, region_count, regions);
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_buffer_to_image;
            r.copy_buffer_to_image.src = src.buffer();
            r.copy_buffer_to_image.dst = dst.image();
            r.copy_buffer_to_image.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            r.copy_buffer_to_image.region_count = region_count;
            r.copy_buffer_to_image.regions = regions;
            d->delayed_records.push_back(r);
        }
    }

    // image and imageview can not be destroyed until command execution ends
    NCNN_XADD(&dst.data->command_refcount, 1);
    d->image_blocks_to_destroy.push_back(dst.data);
}

void VkCompute::record_clone(const VkImageMat& src, VkMat& dst, const Option& opt)
{
    //     NCNN_LOGE("record_clone image to buffer");

    // create dst
    dst.create_like(src, opt.blob_vkallocator);
    if (dst.empty())
        return;

    // image layout transform any @ any to transfer-src-optimal @ compute
    if (src.data->access_flags & VK_ACCESS_TRANSFER_WRITE_BIT || src.data->image_layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL || src.data->stage_flags != VK_PIPELINE_STAGE_TRANSFER_BIT)
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = src.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barriers[0].oldLayout = src.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = src.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = src.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image transfer-src-optimal @ compute
        src.data->access_flags = VK_ACCESS_TRANSFER_READ_BIT;
        src.data->image_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        src.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    {
        // barrier device any @ any to transfer-write @ compute
        if (dst.data->access_flags)
        {
            VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
            barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barriers[0].pNext = 0;
            barriers[0].srcAccessMask = dst.data->access_flags;
            barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barriers[0].buffer = dst.buffer();
            barriers[0].offset = dst.data->offset;
            barriers[0].size = dst.data->capacity;

            VkPipelineStageFlags src_stage = dst.data->stage_flags;
            VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

            if (vkdev->info.support_VK_KHR_push_descriptor())
            {
                vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, barriers, 0, 0);
                delete[] barriers;
            }
            else
            {
                VkComputePrivate::record r;
                r.type = VkComputePrivate::record::TYPE_buffer_barrers;
                r.buffer_barrers.src_stage = src_stage;
                r.buffer_barrers.dst_stage = dst_stage;
                r.buffer_barrers.barrier_count = 1;
                r.buffer_barrers.barriers = barriers;
                d->delayed_records.push_back(r);
            }
        }

        // mark device transfer-write @ transfer
        dst.data->access_flags = VK_ACCESS_TRANSFER_WRITE_BIT;
        dst.data->stage_flags = VK_PIPELINE_STAGE_TRANSFER_BIT;
    }

    // record image to device
    {
        int region_count;
        VkBufferImageCopy* regions;
        if (src.elemsize * src.w * src.h % 16 == 0)
        {
            region_count = 1;
            regions = new VkBufferImageCopy[1];
            regions[0].bufferOffset = dst.buffer_offset();
            regions[0].bufferRowLength = 0;
            regions[0].bufferImageHeight = 0;
            regions[0].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            regions[0].imageSubresource.mipLevel = 0;
            regions[0].imageSubresource.baseArrayLayer = 0;
            regions[0].imageSubresource.layerCount = 1;
            regions[0].imageOffset.x = 0;
            regions[0].imageOffset.y = 0;
            regions[0].imageOffset.z = 0;
            regions[0].imageExtent.width = src.data->width;
            regions[0].imageExtent.height = src.data->height;
            regions[0].imageExtent.depth = src.data->depth;
        }
        else
        {
            region_count = src.c;
            regions = new VkBufferImageCopy[region_count];
            for (int i = 0; i < region_count; i++)
            {
                regions[i].bufferOffset = dst.buffer_offset() + dst.cstep * dst.elemsize * i;
                regions[i].bufferRowLength = 0;
                regions[i].bufferImageHeight = 0;
                regions[i].imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                regions[i].imageSubresource.mipLevel = 0;
                regions[i].imageSubresource.baseArrayLayer = 0;
                regions[i].imageSubresource.layerCount = 1;
                regions[i].imageOffset.x = 0;
                regions[i].imageOffset.y = 0;
                regions[i].imageOffset.z = i;
                regions[i].imageExtent.width = src.data->width;
                regions[i].imageExtent.height = src.data->height;
                regions[i].imageExtent.depth = 1;
            }
        }

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdCopyImageToBuffer(d->compute_command_buffer, src.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst.buffer(), region_count, regions);
            delete[] regions;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_copy_image_to_buffer;
            r.copy_image_to_buffer.src = src.image();
            r.copy_image_to_buffer.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            r.copy_image_to_buffer.dst = dst.buffer();
            r.copy_image_to_buffer.region_count = region_count;
            r.copy_image_to_buffer.regions = regions;
            d->delayed_records.push_back(r);
        }
    }

    // image and imageview can not be destroyed until command execution ends
    NCNN_XADD(&src.data->command_refcount, 1);
    d->image_blocks_to_destroy.push_back(src.data);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& bindings, const std::vector<vk_constant_type>& constants, const VkMat& dispatcher)
{
    record_pipeline(pipeline, bindings, std::vector<VkImageMat>(), constants, dispatcher);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkImageMat>& bindings, const std::vector<vk_constant_type>& constants, const VkImageMat& dispatcher)
{
    record_pipeline(pipeline, std::vector<VkMat>(), bindings, constants, dispatcher);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const VkMat& dispatcher)
{
    Mat dispatcher_mat(dispatcher.w, dispatcher.h, dispatcher.d, dispatcher.c, (void*)0);

    record_pipeline(pipeline, buffer_bindings, image_bindings, constants, dispatcher_mat);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const VkImageMat& dispatcher)
{
    Mat dispatcher_mat(dispatcher.w, dispatcher.h, dispatcher.d, dispatcher.c, (void*)0);

    record_pipeline(pipeline, buffer_bindings, image_bindings, constants, dispatcher_mat);
}

void VkCompute::record_pipeline(const Pipeline* pipeline, const std::vector<VkMat>& _buffer_bindings, const std::vector<VkImageMat>& image_bindings, const std::vector<vk_constant_type>& constants, const Mat& dispatcher)
{
    //     NCNN_LOGE("record_pipeline %p", pipeline);

    bool need_resolve = false;
    for (size_t i = 0; i < _buffer_bindings.size(); i++)
    {
        if (is_deferred_buffer(_buffer_bindings[i].data))
        {
            need_resolve = true;
            break;
        }
    }

    // upload weights in host memory or disk into temporary buffers
    std::vector<VkMat> resolved_buffer_bindings;
    if (need_resolve)
    {
        // skip this dispatch if any weight cannot be uploaded
        if (d->resolve_weights(_buffer_bindings, resolved_buffer_bindings) != 0)
            return;
    }

    const std::vector<VkMat>& buffer_bindings = need_resolve ? resolved_buffer_bindings : _buffer_bindings;

    const int buffer_binding_count = (int)buffer_bindings.size();
    const int image_binding_count = (int)image_bindings.size();
    const int constant_count = (int)constants.size();

    const int binding_count = buffer_binding_count + image_binding_count;
    const ShaderInfo& shader_info = pipeline->shader_info();

    if (binding_count != shader_info.binding_count)
    {
        NCNN_LOGE("binding_count not match, expect %d but got %d + %d", shader_info.binding_count, buffer_binding_count, image_binding_count);
    }

    if (constant_count != shader_info.push_constant_count)
    {
        NCNN_LOGE("push_constant_count not match, expect %d but got %d", shader_info.push_constant_count, constant_count);
    }

    int buffer_index = 0;
    int image_index = 0;
    for (int i = 0; i < binding_count; i++)
    {
        int binding_type = shader_info.binding_types[i];

        if (binding_type == 1)
        {
            const VkMat& binding = buffer_bindings[buffer_index];
            buffer_index++;
            // empty bindings use device-owned descriptors without mutable command state
            if (binding.empty())
                continue;

            //             NCNN_LOGE("binding #%d buffer = %d %d %d %d @ %lu %d = %p +%ld ~%ld", i, binding.dims, binding.w, binding.h, binding.c, binding.elemsize, binding.elempack, binding.buffer(), binding.buffer_offset(), binding.buffer_capacity());

            barrier_readwrite(binding);
        }
        else if (binding_type == 2)
        {
            const VkImageMat& binding = image_bindings[image_index];
            image_index++;
            if (binding.empty())
                continue;

            //             NCNN_LOGE("binding #%d image = %d %d %d %d @ %lu %d = %p +%ld ~%ld %p", i, binding.dims, binding.w, binding.h, binding.c, binding.elemsize, binding.elempack, binding.image(), binding.data->bind_offset, binding.data->bind_capacity, binding.imageview());

            barrier_readwrite(binding);

            // image and imageview can not be destroyed until command execution ends
            NCNN_XADD(&binding.data->command_refcount, 1);
            d->image_blocks_to_destroy.push_back(binding.data);
        }
        else // if (binding_type == 3)
        {
            const VkImageMat& binding = image_bindings[image_index];
            image_index++;
            if (binding.empty())
                continue;

            //             NCNN_LOGE("binding #%d sampler = %d %d %d %d @ %lu %d = %p +%ld ~%ld %p", i, binding.dims, binding.w, binding.h, binding.c, binding.elemsize, binding.elempack, binding.image(), binding.data->bind_offset, binding.data->bind_capacity, binding.imageview());

            // if the same image used for both storage image and combined image sampler
            // only apply image layout transition to general
            bool image_read_write = false;
            for (int j = 0; j < image_binding_count; j++)
            {
                if (shader_info.binding_types[j] == 2 && binding.data == image_bindings[j].data)
                {
                    // the same image is used as storage image, skip it
                    image_read_write = true;
                    break;
                }
            }
            if (image_read_write)
                continue;

            barrier_readonly(binding);

            // image and imageview can not be destroyed until command execution ends
            NCNN_XADD(&binding.data->command_refcount, 1);
            d->image_blocks_to_destroy.push_back(binding.data);
        }
    }

    // record bind pipeline
    {
        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdBindPipeline(d->compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline());
#if NCNN_COVERAGE
            vkdev->bind_shader_coverage(d->compute_command_buffer, pipeline->pipeline_layout());
#endif
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_pipeline;
            r.bind_pipeline.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_pipeline.pipeline = pipeline->pipeline();
#if NCNN_COVERAGE
            r.bind_pipeline.pipeline_layout = pipeline->pipeline_layout();
#endif
            d->delayed_records.push_back(r);
        }
    }

    // record update bindings
    if (binding_count > 0)
    {
        std::vector<unsigned char> descriptorInfos;
        {
            descriptorInfos.resize(sizeof(VkDescriptorBufferInfo) * buffer_binding_count + sizeof(VkDescriptorImageInfo) * image_binding_count);

            unsigned char* p_descriptorInfos = descriptorInfos.data();
            int descriptorBufferInfo_index = 0;
            int descriptorImageInfo_index = 0;
            for (int i = 0; i < binding_count; i++)
            {
                int binding_type = shader_info.binding_types[i];

                if (binding_type == 1)
                {
                    const VkMat& binding = buffer_bindings[descriptorBufferInfo_index].empty() ? vkdev->get_dummy_buffer() : buffer_bindings[descriptorBufferInfo_index];
                    descriptorBufferInfo_index++;

                    VkDescriptorBufferInfo descriptorBufferInfo;
                    descriptorBufferInfo.buffer = binding.buffer();
                    descriptorBufferInfo.offset = binding.buffer_offset();
                    descriptorBufferInfo.range = binding.buffer_capacity();

                    memcpy(p_descriptorInfos, &descriptorBufferInfo, sizeof(VkDescriptorBufferInfo));
                    p_descriptorInfos += sizeof(VkDescriptorBufferInfo);
                }
                else //if (binding_type == 2 || binding_type == 3)
                {
                    const VkImageMat& binding = image_bindings[descriptorImageInfo_index].empty() ? vkdev->get_dummy_image() : image_bindings[descriptorImageInfo_index];
                    descriptorImageInfo_index++;

                    // we always use immutable nearest sampler set in descroptor layout during pipeline creation
                    VkDescriptorImageInfo descriptorImageInfo;
                    descriptorImageInfo.sampler = 0;
                    descriptorImageInfo.imageView = binding.imageview();
                    descriptorImageInfo.imageLayout = binding.data->image_layout;

                    memcpy(p_descriptorInfos, &descriptorImageInfo, sizeof(VkDescriptorImageInfo));
                    p_descriptorInfos += sizeof(VkDescriptorImageInfo);
                }
            }
        }

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkdev->vkCmdPushDescriptorSetWithTemplateKHR(d->compute_command_buffer, pipeline->descriptor_update_template(), pipeline->pipeline_layout(), 0, descriptorInfos.data());
        }
        else
        {
            // create new descriptor_pool and descriptorset
            VkDescriptorPool descriptor_pool;
            {
                int image_binding_count = 0;
                int sampler_binding_count = 0;
                for (int i = 0; i < binding_count; i++)
                {
                    int binding_type = shader_info.binding_types[i];

                    if (binding_type == 2)
                        image_binding_count++;
                    else if (binding_type == 3)
                        sampler_binding_count++;
                }

                // VUID-VkDescriptorPoolSize-descriptorCount-00302: each
                // descriptorCount must be > 0. Skip unused descriptor types
                // (common on buffer-only compute shaders; Mesa v3dv asserts).
                // See https://github.com/Tencent/ncnn/issues/6951
                VkDescriptorPoolSize poolSizes[3];
                uint32_t pool_size_count = 0;
                if (buffer_binding_count > 0)
                {
                    poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    poolSizes[pool_size_count].descriptorCount = buffer_binding_count;
                    pool_size_count++;
                }
                if (image_binding_count > 0)
                {
                    poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    poolSizes[pool_size_count].descriptorCount = image_binding_count;
                    pool_size_count++;
                }
                if (sampler_binding_count > 0)
                {
                    poolSizes[pool_size_count].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    poolSizes[pool_size_count].descriptorCount = sampler_binding_count;
                    pool_size_count++;
                }

                VkDescriptorPoolCreateInfo descriptorPoolCreateInfo;
                descriptorPoolCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                descriptorPoolCreateInfo.pNext = 0;
                descriptorPoolCreateInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
                descriptorPoolCreateInfo.maxSets = 1;
                descriptorPoolCreateInfo.poolSizeCount = pool_size_count;
                descriptorPoolCreateInfo.pPoolSizes = poolSizes;

                VkResult ret = vkCreateDescriptorPool(vkdev->vkdevice(), &descriptorPoolCreateInfo, 0, &descriptor_pool);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkCreateDescriptorPool failed %d", ret);
                    return;
                }
            }

            VkDescriptorSet descriptorset;
            {
                VkDescriptorSetLayout descriptorset_layout = pipeline->descriptorset_layout();

                VkDescriptorSetAllocateInfo descriptorSetAllocateInfo;
                descriptorSetAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                descriptorSetAllocateInfo.pNext = 0;
                descriptorSetAllocateInfo.descriptorPool = descriptor_pool;
                descriptorSetAllocateInfo.descriptorSetCount = 1;
                descriptorSetAllocateInfo.pSetLayouts = &descriptorset_layout;

                VkResult ret = vkAllocateDescriptorSets(vkdev->vkdevice(), &descriptorSetAllocateInfo, &descriptorset);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkAllocateDescriptorSets failed %d", ret);
                    vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pool, 0);
                    return;
                }
            }
            d->descriptor_pools.push_back(descriptor_pool);
            d->descriptorsets.push_back(descriptorset);

            if (vkdev->info.support_VK_KHR_descriptor_update_template())
            {
                vkdev->vkUpdateDescriptorSetWithTemplateKHR(vkdev->vkdevice(), descriptorset, pipeline->descriptor_update_template(), descriptorInfos.data());
            }
            else
            {
                std::vector<VkWriteDescriptorSet> writeDescriptorSets(binding_count);
                {
                    const unsigned char* p_descriptorInfos = descriptorInfos.data();
                    for (int i = 0; i < binding_count; i++)
                    {
                        int binding_type = shader_info.binding_types[i];

                        writeDescriptorSets[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writeDescriptorSets[i].pNext = 0;
                        writeDescriptorSets[i].dstSet = descriptorset;
                        writeDescriptorSets[i].dstBinding = i;
                        writeDescriptorSets[i].dstArrayElement = 0;
                        writeDescriptorSets[i].descriptorCount = 1;
                        writeDescriptorSets[i].pTexelBufferView = 0;

                        if (binding_type == 1)
                        {
                            writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                            writeDescriptorSets[i].pImageInfo = 0;
                            writeDescriptorSets[i].pBufferInfo = (const VkDescriptorBufferInfo*)p_descriptorInfos;

                            p_descriptorInfos += sizeof(VkDescriptorBufferInfo);
                        }
                        else if (binding_type == 2)
                        {
                            writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                            writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_descriptorInfos;
                            writeDescriptorSets[i].pBufferInfo = 0;

                            p_descriptorInfos += sizeof(VkDescriptorImageInfo);
                        }
                        else // if (binding_type == 3)
                        {
                            writeDescriptorSets[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            writeDescriptorSets[i].pImageInfo = (const VkDescriptorImageInfo*)p_descriptorInfos;
                            writeDescriptorSets[i].pBufferInfo = 0;

                            p_descriptorInfos += sizeof(VkDescriptorImageInfo);
                        }
                    }
                }

                vkUpdateDescriptorSets(vkdev->vkdevice(), binding_count, writeDescriptorSets.data(), 0, 0);
            }

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_descriptorsets;
            r.bind_descriptorsets.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_descriptorsets.pipeline_layout = pipeline->pipeline_layout();
            r.bind_descriptorsets.descriptorset_count = 1;
            r.bind_descriptorsets.descriptorset_offset = d->descriptorsets.size() - 1;
            d->delayed_records.push_back(r);
        }
    }

    // record push constants and dispatch
    {
        uint32_t group_count_x = ((uint64_t)dispatcher.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        uint32_t group_count_y = ((uint64_t)dispatcher.h * (dispatcher.d ? dispatcher.d : 1) + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        uint32_t group_count_z = ((uint64_t)dispatcher.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        uint32_t max_group_count_x = vkdev->info.max_workgroup_count_x();
        uint32_t max_group_count_y = vkdev->info.max_workgroup_count_y();
        uint32_t max_group_count_z = vkdev->info.max_workgroup_count_z();

        std::vector<vk_constant_type> values(constant_count + 6);
        uint32_t constant_size = values.size() * sizeof(vk_constant_type);
        for (int i = 0; i < constant_count; i++)
            values[i] = constants[i];
        values[constant_count + 3].u32 = group_count_x;
        values[constant_count + 4].u32 = group_count_y;
        values[constant_count + 5].u32 = group_count_z;

        // split the logical grid into disjoint rectangles
        // all dispatches share the same pipeline and descriptors; only the workgroup base changes
        for (uint64_t z = 0; z < group_count_z; z += max_group_count_z)
        {
            for (uint64_t y = 0; y < group_count_y; y += max_group_count_y)
            {
                for (uint64_t x = 0; x < group_count_x; x += max_group_count_x)
                {
                    values[constant_count + 0].u32 = (uint32_t)x;
                    values[constant_count + 1].u32 = (uint32_t)y;
                    values[constant_count + 2].u32 = (uint32_t)z;

                    uint32_t gx = (uint32_t)std::min((uint64_t)max_group_count_x, group_count_x - x);
                    uint32_t gy = (uint32_t)std::min((uint64_t)max_group_count_y, group_count_y - y);
                    uint32_t gz = (uint32_t)std::min((uint64_t)max_group_count_z, group_count_z - z);

                    if (vkdev->info.support_VK_KHR_push_descriptor())
                    {
                        vkCmdPushConstants(d->compute_command_buffer, pipeline->pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, constant_size, values.data());
                        vkCmdDispatch(d->compute_command_buffer, gx, gy, gz);
                    }
                    else
                    {
                        {
                            unsigned char* constant_values = new unsigned char[constant_size];
                            memcpy(constant_values, values.data(), constant_size);
                            VkComputePrivate::record r;
                            r.type = VkComputePrivate::record::TYPE_push_constants;
                            r.push_constants.pipeline_layout = pipeline->pipeline_layout();
                            r.push_constants.stage_flags = VK_SHADER_STAGE_COMPUTE_BIT;
                            r.push_constants.size = constant_size;
                            r.push_constants.values = constant_values;
                            d->delayed_records.push_back(r);
                        }

                        VkComputePrivate::record r;
                        r.type = VkComputePrivate::record::TYPE_dispatch;
                        r.dispatch.group_count_x = gx;
                        r.dispatch.group_count_y = gy;
                        r.dispatch.group_count_z = gz;
                        d->delayed_records.push_back(r);
                    }
                }
            }
        }

        d->pending_dispatch_total += (uint64_t)group_count_x * group_count_y * group_count_z;
    }
}

#if NCNN_BENCHMARK
void VkCompute::record_write_timestamp(uint32_t query)
{
    if (vkdev->info.support_VK_KHR_push_descriptor())
    {
        if (d->query_pool)
            vkCmdWriteTimestamp(d->compute_command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, d->query_pool, query);
    }
    else
    {
        VkComputePrivate::record r;
        r.type = VkComputePrivate::record::TYPE_write_timestamp;
        r.write_timestamp.query = query;
        d->delayed_records.push_back(r);
    }
}
#endif // NCNN_BENCHMARK

#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
void VkCompute::record_import_android_hardware_buffer(const ImportAndroidHardwareBufferPipeline* pipeline, const VkImageMat& src, const VkMat& dst)
{
    barrier_readwrite(dst);

    // image layout transform undefined @ null to general @ compute
    {
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = 0;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barriers[0].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = src.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }
    }

    // record bind pipeline
    {
        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdBindPipeline(d->compute_command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline->pipeline());
#if NCNN_COVERAGE
            vkdev->bind_shader_coverage(d->compute_command_buffer, pipeline->pipeline_layout());
#endif
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_pipeline;
            r.bind_pipeline.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_pipeline.pipeline = pipeline->pipeline();
#if NCNN_COVERAGE
            r.bind_pipeline.pipeline_layout = pipeline->pipeline_layout();
#endif
            d->delayed_records.push_back(r);
        }
    }

    // record update bindings
    {
        VkDescriptorImageInfo descriptorImageInfo;
        descriptorImageInfo.sampler = pipeline->sampler;
        descriptorImageInfo.imageView = src.imageview();
        descriptorImageInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        VkDescriptorBufferInfo descriptorBufferInfo;
        descriptorBufferInfo.buffer = dst.buffer();
        descriptorBufferInfo.offset = dst.buffer_offset();
        descriptorBufferInfo.range = dst.total() * dst.elemsize;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            struct ImportAndroidHardwareBufferDescriptorInfo
            {
                VkDescriptorImageInfo imageInfo;
                VkDescriptorBufferInfo bufferInfo;
                VkDescriptorBufferInfo buffer4Info;
            };

            ImportAndroidHardwareBufferDescriptorInfo info;
            info.imageInfo = descriptorImageInfo;
            info.bufferInfo = descriptorBufferInfo;
            info.buffer4Info = descriptorBufferInfo;

            vkdev->vkCmdPushDescriptorSetWithTemplateKHR(d->compute_command_buffer, pipeline->descriptor_update_template(), pipeline->pipeline_layout(), 0, &info);
        }
        else
        {
            // create new descriptor_pool and descriptorset
            VkDescriptorPool descriptor_pool;
            {
                VkDescriptorPoolSize poolSizes[2];
                poolSizes[0].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                poolSizes[0].descriptorCount = 1;
                poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                poolSizes[1].descriptorCount = 2;

                VkDescriptorPoolCreateInfo descriptorPoolCreateInfo;
                descriptorPoolCreateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                descriptorPoolCreateInfo.pNext = 0;
                descriptorPoolCreateInfo.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
                descriptorPoolCreateInfo.maxSets = 1;
                descriptorPoolCreateInfo.poolSizeCount = 2;
                descriptorPoolCreateInfo.pPoolSizes = poolSizes;

                VkResult ret = vkCreateDescriptorPool(vkdev->vkdevice(), &descriptorPoolCreateInfo, 0, &descriptor_pool);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkCreateDescriptorPool failed %d", ret);
                    return;
                }
            }

            VkDescriptorSet descriptorset;
            {
                VkDescriptorSetLayout descriptorset_layout = pipeline->descriptorset_layout();

                VkDescriptorSetAllocateInfo descriptorSetAllocateInfo;
                descriptorSetAllocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                descriptorSetAllocateInfo.pNext = 0;
                descriptorSetAllocateInfo.descriptorPool = descriptor_pool;
                descriptorSetAllocateInfo.descriptorSetCount = 1;
                descriptorSetAllocateInfo.pSetLayouts = &descriptorset_layout;

                VkResult ret = vkAllocateDescriptorSets(vkdev->vkdevice(), &descriptorSetAllocateInfo, &descriptorset);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkAllocateDescriptorSets failed %d", ret);
                    vkDestroyDescriptorPool(vkdev->vkdevice(), descriptor_pool, 0);
                    return;
                }
            }
            d->descriptor_pools.push_back(descriptor_pool);
            d->descriptorsets.push_back(descriptorset);

            if (vkdev->info.support_VK_KHR_descriptor_update_template())
            {
                struct ImportAndroidHardwareBufferDescriptorInfo
                {
                    VkDescriptorImageInfo imageInfo;
                    VkDescriptorBufferInfo bufferInfo;
                    VkDescriptorBufferInfo buffer4Info;
                };

                ImportAndroidHardwareBufferDescriptorInfo info;
                info.imageInfo = descriptorImageInfo;
                info.bufferInfo = descriptorBufferInfo;
                info.buffer4Info = descriptorBufferInfo;

                vkdev->vkUpdateDescriptorSetWithTemplateKHR(vkdev->vkdevice(), descriptorset, pipeline->descriptor_update_template(), &info);
            }
            else
            {
                VkWriteDescriptorSet writeDescriptorSets[3];
                writeDescriptorSets[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writeDescriptorSets[0].pNext = 0;
                writeDescriptorSets[0].dstSet = descriptorset;
                writeDescriptorSets[0].dstBinding = 0;
                writeDescriptorSets[0].dstArrayElement = 0;
                writeDescriptorSets[0].descriptorCount = 1;
                writeDescriptorSets[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                writeDescriptorSets[0].pImageInfo = &descriptorImageInfo;
                writeDescriptorSets[0].pBufferInfo = 0;
                writeDescriptorSets[0].pTexelBufferView = 0;
                writeDescriptorSets[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writeDescriptorSets[1].pNext = 0;
                writeDescriptorSets[1].dstSet = descriptorset;
                writeDescriptorSets[1].dstBinding = 1;
                writeDescriptorSets[1].dstArrayElement = 0;
                writeDescriptorSets[1].descriptorCount = 1;
                writeDescriptorSets[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writeDescriptorSets[1].pImageInfo = 0;
                writeDescriptorSets[1].pBufferInfo = &descriptorBufferInfo;
                writeDescriptorSets[1].pTexelBufferView = 0;
                writeDescriptorSets[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writeDescriptorSets[2].pNext = 0;
                writeDescriptorSets[2].dstSet = descriptorset;
                writeDescriptorSets[2].dstBinding = 2;
                writeDescriptorSets[2].dstArrayElement = 0;
                writeDescriptorSets[2].descriptorCount = 1;
                writeDescriptorSets[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writeDescriptorSets[2].pImageInfo = 0;
                writeDescriptorSets[2].pBufferInfo = &descriptorBufferInfo;
                writeDescriptorSets[2].pTexelBufferView = 0;

                vkUpdateDescriptorSets(vkdev->vkdevice(), 3, writeDescriptorSets, 0, 0);
            }

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_bind_descriptorsets;
            r.bind_descriptorsets.bind_point = VK_PIPELINE_BIND_POINT_COMPUTE;
            r.bind_descriptorsets.pipeline_layout = pipeline->pipeline_layout();
            r.bind_descriptorsets.descriptorset_count = 1;
            r.bind_descriptorsets.descriptorset_offset = d->descriptorsets.size() - 1;
            d->delayed_records.push_back(r);
        }
    }

    // record dispatch
    {
        uint32_t group_count_x = (dst.w + pipeline->local_size_x() - 1) / pipeline->local_size_x();
        uint32_t group_count_y = (dst.h + pipeline->local_size_y() - 1) / pipeline->local_size_y();
        uint32_t group_count_z = (dst.c + pipeline->local_size_z() - 1) / pipeline->local_size_z();

        uint32_t values[6] = {0, 0, 0, group_count_x, group_count_y, group_count_z};

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPushConstants(d->compute_command_buffer, pipeline->pipeline_layout(), VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(values), values);
            vkCmdDispatch(d->compute_command_buffer, group_count_x, group_count_y, group_count_z);
        }
        else
        {
            {
                unsigned char* constant_values = new unsigned char[sizeof(values)];
                memcpy(constant_values, values, sizeof(values));

                VkComputePrivate::record r;
                r.type = VkComputePrivate::record::TYPE_push_constants;
                r.push_constants.pipeline_layout = pipeline->pipeline_layout();
                r.push_constants.stage_flags = VK_SHADER_STAGE_COMPUTE_BIT;
                r.push_constants.size = sizeof(values);
                r.push_constants.values = constant_values;
                d->delayed_records.push_back(r);
            }

            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_dispatch;
            r.dispatch.group_count_x = group_count_x;
            r.dispatch.group_count_y = group_count_y;
            r.dispatch.group_count_z = group_count_z;
            d->delayed_records.push_back(r);
        }
    }
}
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API

int VkCompute::submit_and_wait()
{
    //     NCNN_LOGE("submit_and_wait");

    int ret = 0;
    // flush deferred records and end command buffer
    {
        if (!vkdev->info.support_VK_KHR_push_descriptor())
        {
            d->flush_records();
        }
        d->clear_records(false);

        d->end_compute_command_buffer();
    }

    // reset fence
    {
        VkResult vkret = vkResetFences(vkdev->vkdevice(), 1, &d->compute_command_fence);
        if (vkret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetFences failed %d", vkret);
            ret = -1;
        }
    }

    // submit final compute, then drain earlier work even if submission fails
    if (ret == 0)
    {
        VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
        if (compute_queue == 0)
        {
            NCNN_LOGE("out of compute queue");
            ret = -1;
        }
        else
        {
            // submit compute
            {
                VkSemaphore waits[4];
                uint32_t wait_count = 0;
                if (d->compute_compute_pending)
                    waits[wait_count++] = d->compute_compute_semaphore;
                if (d->upload_compute_pending)
                    waits[wait_count++] = d->upload_compute_semaphore;
                // a group with only mapped host writes has no upload notification
                if (d->compute_upload_pending)
                    waits[wait_count++] = d->compute_upload_semaphore;
                // consume the upload-chain tail so all four handles can survive reset
                if (d->upload_upload_pending)
                    waits[wait_count++] = d->upload_upload_semaphore;
                VkPipelineStageFlags wait_stages[4] = {VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT};

                VkSubmitInfo submitInfo;
                submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                submitInfo.pNext = 0;
                submitInfo.waitSemaphoreCount = wait_count;
                submitInfo.pWaitSemaphores = waits;
                submitInfo.pWaitDstStageMask = wait_stages;
                submitInfo.commandBufferCount = 1;
                submitInfo.pCommandBuffers = &d->compute_command_buffer;
                submitInfo.signalSemaphoreCount = 0;
                submitInfo.pSignalSemaphores = 0;

                VkResult vkret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);
                if (vkret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkQueueSubmit failed %d", vkret);
                    ret = -1;
                }
                else
                {
                    d->executing = true;
                    d->compute_compute_pending = false;
                    d->compute_upload_pending = false;
                    d->upload_compute_pending = false;
                }
            }

            vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
        }
    }

    // wait
    if (d->executing)
    {
        if (d->wait_fence(d->compute_command_fence) != 0)
            return -1;
        d->executing = false;
    }
    if (d->upload_upload_pending)
    {
        if (d->wait_fence(d->upload_command_fence) != 0)
            return -1;
        d->upload_upload_pending = false;
    }

    // discard unconsumed signals after interrupted submission
    if (d->compute_compute_pending)
    {
        d->destroy_semaphores();
    }
    if (ret != 0)
        return -1;

    // handle deferred post records
    for (size_t i = 0; i < d->delayed_records.size(); i++)
    {
        const VkComputePrivate::record& r = d->delayed_records[i];

        switch (r.type)
        {
        case VkComputePrivate::record::TYPE_post_download:
        {
            const VkMat& src = d->download_post_buffers[r.post_download.download_post_buffer_mat_offset];
            Mat& dst = d->download_post_mats_fp16[r.post_download.download_post_mat_fp16_offset];

            // NCNN_LOGE("post_download  %p +%d ~%d  -> %p", src.buffer(), src.buffer_offset(), src.buffer_capacity(), dst.data);

            src.allocator->invalidate(src.data);
            for (int b = 0; b < dst.n; b++)
            {
                const VkMat src_b = src.batch(b);
                Mat dst_b = dst.batch(b);
                memcpy(dst_b.data, src_b.mapped_ptr(), dst_b.total() * dst_b.elemsize);
            }
            break;
        }
        case VkComputePrivate::record::TYPE_post_cast_float16_to_float32:
        {
            // NCNN_LOGE("post_cast_float16_to_float32");

            const Mat& src = d->download_post_mats_fp16[r.post_cast_float16_to_float32.download_post_mat_fp16_offset];
            Mat& dst = d->download_post_mats[r.post_cast_float16_to_float32.download_post_mat_offset];

            Option opt;
            opt.num_threads = r.post_cast_float16_to_float32.num_threads;
            opt.blob_allocator = dst.allocator;
            ncnn::cast_float16_to_float32(src, dst, opt);
            break;
        }
        case VkComputePrivate::record::TYPE_post_cast_bfloat16_to_float32:
        {
            // NCNN_LOGE("post_cast_bfloat16_to_float32");

            const Mat& src = d->download_post_mats_fp16[r.post_cast_bfloat16_to_float32.download_post_mat_bf16_offset];
            Mat& dst = d->download_post_mats[r.post_cast_bfloat16_to_float32.download_post_mat_offset];

            Option opt;
            opt.num_threads = r.post_cast_bfloat16_to_float32.num_threads;
            opt.blob_allocator = dst.allocator;
            ncnn::cast_bfloat16_to_float32(src, dst, opt);
            break;
        }
        default:
            break;
        }
    }

    d->clear_records(true);
    d->weight_buffers.clear();
    d->weight_staging_buffers.clear();

    d->pending_dispatch_total = 0;

    return 0;
}

int VkCompute::reset()
{
    if (d->executing)
    {
        if (d->wait_fence(d->compute_command_fence) != 0)
            return -1;
        d->executing = false;
    }
    if (d->upload_upload_pending)
    {
        if (d->wait_fence(d->upload_command_fence) != 0)
            return -1;
        d->upload_upload_pending = false;
    }

    if (d->compute_compute_pending)
    {
        d->destroy_semaphores();
    }

    // reset command buffers before releasing upload and weight views
    if (d->reset_command_buffer(d->compute_command_buffer) != 0)
        return -1;
    if (d->reset_command_buffer(d->upload_command_buffer) != 0)
        return -1;

    d->upload_staging_buffers.clear();
    d->download_post_buffers.clear();
    d->download_post_mats_fp16.clear();
    d->download_post_mats.clear();

    d->clear_image_blocks();
    d->clear_descriptorsets();

    d->clear_records(true);
    d->weight_buffers.clear();
    d->weight_staging_buffers.clear();

    d->pending_dispatch_total = 0;

    // reset compute command fence
    {
        VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &d->compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetFences failed %d", ret);
            return -1;
        }
    }

    if (d->create_semaphores() != 0)
        return -1;

    // begin compute command buffer
    {
        d->begin_command_buffer(d->compute_command_buffer);
    }

#if NCNN_BENCHMARK
    if (d->query_pool)
    {
        vkCmdResetQueryPool(d->compute_command_buffer, d->query_pool, 0, d->query_count);
    }
#endif // NCNN_BENCHMARK

    return 0;
}

uint64_t VkCompute::pending_dispatch_total() const
{
    return d->pending_dispatch_total;
}

#if NCNN_BENCHMARK
int VkCompute::create_query_pool(uint32_t _query_count)
{
    d->query_count = _query_count;

    VkQueryPoolCreateInfo queryPoolCreateInfo;
    queryPoolCreateInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryPoolCreateInfo.pNext = 0;
    queryPoolCreateInfo.flags = 0;
    queryPoolCreateInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryPoolCreateInfo.queryCount = d->query_count;
    queryPoolCreateInfo.pipelineStatistics = 0;

    VkResult ret = vkCreateQueryPool(vkdev->vkdevice(), &queryPoolCreateInfo, 0, &d->query_pool);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateQueryPool failed %d", ret);
        return -1;
    }

    if (d->query_pool)
        vkCmdResetQueryPool(d->compute_command_buffer, d->query_pool, 0, d->query_count);

    return 0;
}

int VkCompute::get_query_pool_results(uint32_t first_query, uint32_t query_count, std::vector<uint64_t>& results)
{
    if (results.size() < first_query + query_count)
    {
        NCNN_LOGE("results not large enough");
        return -1;
    }

    VkResult ret = vkGetQueryPoolResults(vkdev->vkdevice(), d->query_pool, first_query, query_count,
                                         query_count * sizeof(uint64_t), results.data() + first_query, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (ret != VK_SUCCESS && ret != VK_NOT_READY)
    {
        NCNN_LOGE("vkGetQueryPoolResults failed %d", ret);
        return -1;
    }

    return 0;
}
#endif // NCNN_BENCHMARK

void VkCompute::barrier_readwrite(const VkMat& binding)
{
    if (binding.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        // barrier device any @ compute/null to shader-readwrite @ compute
        VkBufferMemoryBarrier* barriers = new VkBufferMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = binding.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].buffer = binding.buffer();
        barriers[0].offset = binding.data->offset;
        barriers[0].size = binding.data->capacity;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, barriers, 0, 0);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_buffer_barrers;
            r.buffer_barrers.src_stage = src_stage;
            r.buffer_barrers.dst_stage = dst_stage;
            r.buffer_barrers.barrier_count = 1;
            r.buffer_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark device shader-readwrite @ compute
        binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}

void VkCompute::barrier_readwrite(const VkImageMat& binding)
{
    if (binding.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT || binding.data->image_layout != VK_IMAGE_LAYOUT_GENERAL || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        // image layout transform any @ any to shader-write @ compute
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = binding.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        barriers[0].oldLayout = binding.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = binding.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image shader-write @ compute
        binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        binding.data->image_layout = VK_IMAGE_LAYOUT_GENERAL;
        binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}

void VkCompute::barrier_readonly(const VkImageMat& binding)
{
    if (binding.data->access_flags & VK_ACCESS_SHADER_WRITE_BIT || binding.data->image_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL || binding.data->stage_flags != VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
    {
        // image layout transform any @ any to shader-readonly-optimal @ compute
        VkImageMemoryBarrier* barriers = new VkImageMemoryBarrier[1];
        barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[0].pNext = 0;
        barriers[0].srcAccessMask = binding.data->access_flags;
        barriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barriers[0].oldLayout = binding.data->image_layout;
        barriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barriers[0].image = binding.image();
        barriers[0].subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        barriers[0].subresourceRange.baseMipLevel = 0;
        barriers[0].subresourceRange.levelCount = 1;
        barriers[0].subresourceRange.baseArrayLayer = 0;
        barriers[0].subresourceRange.layerCount = 1;

        VkPipelineStageFlags src_stage = binding.data->stage_flags;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

        if (vkdev->info.support_VK_KHR_push_descriptor())
        {
            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 0, 0, 1, barriers);
            delete[] barriers;
        }
        else
        {
            VkComputePrivate::record r;
            r.type = VkComputePrivate::record::TYPE_image_barrers;
            r.image_barrers.src_stage = src_stage;
            r.image_barrers.dst_stage = dst_stage;
            r.image_barrers.barrier_count = 1;
            r.image_barrers.barriers = barriers;
            d->delayed_records.push_back(r);
        }

        // mark image shader-readonly-optimal @ compute
        binding.data->access_flags = VK_ACCESS_SHADER_READ_BIT;
        binding.data->image_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        binding.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    }
}

class VkTransferPrivate
{
public:
    VkTransferPrivate(const VulkanDevice* _vkdev);
    ~VkTransferPrivate();

    int init();
    int begin_command_buffer();
    int end_command_buffer();

    const VulkanDevice* vkdev;

    uint64_t pending_upload_total;

    VkCommandPool compute_command_pool;
    VkCommandPool transfer_command_pool;

    VkCommandBuffer upload_command_buffer;
    VkCommandBuffer compute_command_buffer;

    VkSemaphore upload_compute_semaphore;

    VkFence upload_command_fence;
    VkFence compute_command_fence;

    std::vector<VkMat> upload_staging_buffers;
};

VkTransferPrivate::VkTransferPrivate(const VulkanDevice* _vkdev)
    : vkdev(_vkdev)
{
    pending_upload_total = 0;

    compute_command_pool = 0;
    transfer_command_pool = 0;

    upload_command_buffer = 0;
    compute_command_buffer = 0;

    upload_compute_semaphore = 0;

    upload_command_fence = 0;
    compute_command_fence = 0;

    init();
}

VkTransferPrivate::~VkTransferPrivate()
{
    vkDestroyFence(vkdev->vkdevice(), compute_command_fence, 0);

    vkFreeCommandBuffers(vkdev->vkdevice(), compute_command_pool, 1, &compute_command_buffer);
    vkDestroyCommandPool(vkdev->vkdevice(), compute_command_pool, 0);

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        vkDestroyFence(vkdev->vkdevice(), upload_command_fence, 0);

        vkDestroySemaphore(vkdev->vkdevice(), upload_compute_semaphore, 0);

        vkFreeCommandBuffers(vkdev->vkdevice(), transfer_command_pool, 1, &upload_command_buffer);
        vkDestroyCommandPool(vkdev->vkdevice(), transfer_command_pool, 0);
    }
}

int VkTransferPrivate::init()
{
    // compute_command_pool
    {
        VkCommandPoolCreateInfo commandPoolCreateInfo;
        commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        commandPoolCreateInfo.pNext = 0;
        commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        commandPoolCreateInfo.queueFamilyIndex = vkdev->info.compute_queue_family_index();

        VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &compute_command_pool);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateCommandPool failed %d", ret);
            return -1;
        }
    }

    // compute_command_buffer
    {
        VkCommandBufferAllocateInfo commandBufferAllocateInfo;
        commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commandBufferAllocateInfo.pNext = 0;
        commandBufferAllocateInfo.commandPool = compute_command_pool;
        commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commandBufferAllocateInfo.commandBufferCount = 1;

        VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &compute_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
            return -1;
        }
    }

    // compute_command_fence
    {
        VkFenceCreateInfo fenceCreateInfo;
        fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        fenceCreateInfo.pNext = 0;
        fenceCreateInfo.flags = 0;

        VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkCreateFence failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        // transfer_command_pool
        {
            VkCommandPoolCreateInfo commandPoolCreateInfo;
            commandPoolCreateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
            commandPoolCreateInfo.pNext = 0;
            commandPoolCreateInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            commandPoolCreateInfo.queueFamilyIndex = vkdev->info.transfer_queue_family_index();

            VkResult ret = vkCreateCommandPool(vkdev->vkdevice(), &commandPoolCreateInfo, 0, &transfer_command_pool);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkCreateCommandPool failed %d", ret);
                return -1;
            }
        }

        // upload_command_buffer
        {
            VkCommandBufferAllocateInfo commandBufferAllocateInfo;
            commandBufferAllocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
            commandBufferAllocateInfo.pNext = 0;
            commandBufferAllocateInfo.commandPool = transfer_command_pool;
            commandBufferAllocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            commandBufferAllocateInfo.commandBufferCount = 1;

            VkResult ret = vkAllocateCommandBuffers(vkdev->vkdevice(), &commandBufferAllocateInfo, &upload_command_buffer);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkAllocateCommandBuffers failed %d", ret);
                return -1;
            }
        }

        // upload_compute_semaphore
        {
            VkSemaphoreCreateInfo semaphoreCreateInfo;
            semaphoreCreateInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
            semaphoreCreateInfo.pNext = 0;
            semaphoreCreateInfo.flags = 0;

            VkResult ret = vkCreateSemaphore(vkdev->vkdevice(), &semaphoreCreateInfo, 0, &upload_compute_semaphore);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkCreateSemaphore failed %d", ret);
                return -1;
            }
        }

        // upload_command_fence
        {
            VkFenceCreateInfo fenceCreateInfo;
            fenceCreateInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
            fenceCreateInfo.pNext = 0;
            fenceCreateInfo.flags = 0;

            VkResult ret = vkCreateFence(vkdev->vkdevice(), &fenceCreateInfo, 0, &upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkCreateFence failed %d", ret);
                return -1;
            }
        }
    }

    begin_command_buffer();

    return 0;
}

int VkTransferPrivate::begin_command_buffer()
{
    {
        VkCommandBufferBeginInfo commandBufferBeginInfo;
        commandBufferBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        commandBufferBeginInfo.pNext = 0;
        commandBufferBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        commandBufferBeginInfo.pInheritanceInfo = 0;

        VkResult ret = vkBeginCommandBuffer(compute_command_buffer, &commandBufferBeginInfo);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkBeginCommandBuffer failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        {
            VkCommandBufferBeginInfo commandBufferBeginInfo;
            commandBufferBeginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            commandBufferBeginInfo.pNext = 0;
            commandBufferBeginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            commandBufferBeginInfo.pInheritanceInfo = 0;

            VkResult ret = vkBeginCommandBuffer(upload_command_buffer, &commandBufferBeginInfo);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkBeginCommandBuffer failed %d", ret);
                return -1;
            }
        }
    }

    return 0;
}

int VkTransferPrivate::end_command_buffer()
{
    {
        VkResult ret = vkEndCommandBuffer(compute_command_buffer);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        {
            VkResult ret = vkEndCommandBuffer(upload_command_buffer);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkEndCommandBuffer failed %d", ret);
                return -1;
            }
        }
    }

    return 0;
}

VkTransfer::VkTransfer(const VulkanDevice* _vkdev)
    : vkdev(_vkdev), d(new VkTransferPrivate(_vkdev))
{
}

VkTransfer::~VkTransfer()
{
    delete d;
}

void VkTransfer::record_upload(const Mat& src, VkMat& dst, const Option& opt, bool flatten)
{
    //     NCNN_LOGE("record_upload src = %d | %d %d %d @ %d", src.dims, src.w, src.h, src.c, src.elempack);

    // NOTE keep the hack here ?
    if (src.elembits() == 32)
    {
        if (opt.use_bf16_storage || opt.use_bf16_packed)
        {
            Mat src_bf16;
            cast_float32_to_bfloat16(src, src_bf16, opt);

            record_upload(src_bf16, dst, opt, flatten);

            return;
        }
        else if (opt.use_fp16_storage || opt.use_fp16_packed)
        {
            Mat src_fp16;
            cast_float32_to_float16(src, src_fp16, opt);

            record_upload(src_fp16, dst, opt, flatten);

            return;
        }
    }

    Mat src_flattened = flatten ? src.reshape(src.w * src.h * src.d * src.c) : src;

    // create dst
    dst.create_like(src_flattened, opt.blob_vkallocator);

    if (dst.empty())
        return;

    if (dst.data->storage_type == 3 && !(dst.data->access_flags & VK_ACCESS_HOST_WRITE_BIT))
    {
        NCNN_LOGE("disk weight is read-only after finalize_weights");
        return;
    }
    if (dst.mapped_ptr())
    {
        // memcpy src_flattened to device
        for (int b = 0; b < src_flattened.n; b++)
        {
            const Mat src_b = src_flattened.batch(b);
            VkMat dst_b = dst.batch(b);
            memcpy(dst_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
        }

        // file mappings are flushed by finalize_weights()
        if (dst.data->storage_type == 3)
            return;

        dst.allocator->flush(dst.data);
        if (dst.data->storage_type == 0)
        {
            // barrier device host-write @ null to shader-read @ compute
            {
                VkBufferMemoryBarrier barrier;
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.pNext = 0;
                barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = dst.buffer();
                barrier.offset = dst.buffer_offset();
                barrier.size = dst.buffer_capacity();

                VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_HOST_BIT;
                VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

                vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, &barrier, 0, 0);
            }

            d->pending_upload_total += dst.buffer_capacity();
        }
        dst.data->access_flags = dst.data->storage_type == 0 ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_HOST_WRITE_BIT;
        dst.data->stage_flags = dst.data->storage_type == 0 ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_HOST_BIT;
        return;
    }

    // create staging
    VkMat dst_staging;
    dst_staging.create_like(src_flattened, opt.staging_vkallocator);
    if (dst_staging.empty())
    {
        dst.release();
        return;
    }

    // memcpy src_flattened to staging
    for (int b = 0; b < src_flattened.n; b++)
    {
        const Mat src_b = src_flattened.batch(b);
        VkMat staging_b = dst_staging.batch(b);
        memcpy(staging_b.mapped_ptr(), src_b.data, src_b.total() * src_b.elemsize);
    }
    dst_staging.allocator->flush(dst_staging.data);

    VkCommandBuffer command_buffer;
    if (vkdev->info.unified_compute_transfer_queue())
    {
        command_buffer = d->compute_command_buffer;
    }
    else
    {
        command_buffer = d->upload_command_buffer;
    }

    // barrier staging host-write @ null to transfer-read @ queue
    {
        VkBufferMemoryBarrier barrier;
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.pNext = 0;
        barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = dst_staging.buffer();
        barrier.offset = dst_staging.buffer_offset();
        barrier.size = dst_staging.buffer_capacity();

        VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_HOST_BIT;
        VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;

        vkCmdPipelineBarrier(command_buffer, src_stage, dst_stage, 0, 0, 0, 1, &barrier, 0, 0);
    }

    // record staging to device
    {
        VkBufferCopy region;
        region.srcOffset = dst_staging.buffer_offset();
        region.dstOffset = dst.buffer_offset();
        region.size = std::min(dst_staging.buffer_capacity(), dst.buffer_capacity());

        vkCmdCopyBuffer(command_buffer, dst_staging.buffer(), dst.buffer(), 1, &region);
    }

    if (vkdev->info.unified_compute_transfer_queue())
    {
        // barrier device transfer-write @ compute to shader-read @ compute
        {
            VkBufferMemoryBarrier barrier;
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.pNext = 0;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.buffer = dst.buffer();
            barrier.offset = dst.buffer_offset();
            barrier.size = dst.buffer_capacity();

            VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

            vkCmdPipelineBarrier(command_buffer, src_stage, dst_stage, 0, 0, 0, 1, &barrier, 0, 0);
        }
    }
    else
    {
        // queue ownership transfer transfer-write @ transfer to shader-read @ compute

        // release
        {
            VkBufferMemoryBarrier barrier;
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.pNext = 0;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = 0;
            barrier.srcQueueFamilyIndex = vkdev->info.transfer_queue_family_index();
            barrier.dstQueueFamilyIndex = vkdev->info.compute_queue_family_index();
            barrier.buffer = dst.buffer();
            barrier.offset = dst.buffer_offset();
            barrier.size = dst.buffer_capacity();

            VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;

            vkCmdPipelineBarrier(d->upload_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, &barrier, 0, 0);
        }

        // acquire
        {
            VkBufferMemoryBarrier barrier;
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.pNext = 0;
            barrier.srcAccessMask = 0;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.srcQueueFamilyIndex = vkdev->info.transfer_queue_family_index();
            barrier.dstQueueFamilyIndex = vkdev->info.compute_queue_family_index();
            barrier.buffer = dst.buffer();
            barrier.offset = dst.buffer_offset();
            barrier.size = dst.buffer_capacity();

            VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

            vkCmdPipelineBarrier(d->compute_command_buffer, src_stage, dst_stage, 0, 0, 0, 1, &barrier, 0, 0);
        }
    }

    dst.data->access_flags = VK_ACCESS_SHADER_READ_BIT;
    dst.data->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

    // stash staging
    d->upload_staging_buffers.push_back(dst_staging);
    d->pending_upload_total += dst.buffer_capacity();
}

int VkTransfer::submit_and_wait()
{
    //     NCNN_LOGE("submit_and_wait");

    // end command buffer
    {
        d->end_command_buffer();
    }

    VkQueue compute_queue = vkdev->acquire_queue(vkdev->info.compute_queue_family_index());
    if (compute_queue == 0)
    {
        NCNN_LOGE("out of compute queue");
        return -1;
    }

    if (vkdev->info.unified_compute_transfer_queue())
    {
        // submit compute
        {
            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = 0;
            submitInfo.pWaitSemaphores = 0;
            submitInfo.pWaitDstStageMask = 0;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &d->compute_command_buffer;
            submitInfo.signalSemaphoreCount = 0;
            submitInfo.pSignalSemaphores = 0;

            VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }
    }
    else
    {
        VkQueue transfer_queue = vkdev->acquire_queue(vkdev->info.transfer_queue_family_index());
        if (transfer_queue == 0)
        {
            NCNN_LOGE("out of transfer queue");
            vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
            return -1;
        }

        // submit upload compute
        {
            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = 0;
            submitInfo.pWaitSemaphores = 0;
            submitInfo.pWaitDstStageMask = 0;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &d->upload_command_buffer;
            submitInfo.signalSemaphoreCount = 1;
            submitInfo.pSignalSemaphores = &d->upload_compute_semaphore;

            VkResult ret = vkQueueSubmit(transfer_queue, 1, &submitInfo, d->upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }
        {
            VkPipelineStageFlags wait_dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT; // FIXME

            VkSubmitInfo submitInfo;
            submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            submitInfo.pNext = 0;
            submitInfo.waitSemaphoreCount = 1;
            submitInfo.pWaitSemaphores = &d->upload_compute_semaphore;
            submitInfo.pWaitDstStageMask = &wait_dst_stage;
            submitInfo.commandBufferCount = 1;
            submitInfo.pCommandBuffers = &d->compute_command_buffer;
            submitInfo.signalSemaphoreCount = 0;
            submitInfo.pSignalSemaphores = 0;

            VkResult ret = vkQueueSubmit(compute_queue, 1, &submitInfo, d->compute_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkQueueSubmit failed %d", ret);
                vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
                vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);
                return -1;
            }
        }

        vkdev->reclaim_queue(vkdev->info.transfer_queue_family_index(), transfer_queue);
    }

    vkdev->reclaim_queue(vkdev->info.compute_queue_family_index(), compute_queue);

    // wait
    if (vkdev->info.unified_compute_transfer_queue())
    {
        VkResult ret = vkWaitForFences(vkdev->vkdevice(), 1, &d->compute_command_fence, VK_TRUE, (uint64_t)-1);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkWaitForFences failed %d", ret);
            return -1;
        }
    }
    else
    {
        VkFence fences[2] = {d->upload_command_fence, d->compute_command_fence};

        VkResult ret = vkWaitForFences(vkdev->vkdevice(), 2, fences, VK_TRUE, (uint64_t)-1);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkWaitForFences failed %d", ret);
            return -1;
        }
    }

    d->pending_upload_total = 0;

    return 0;
}

int VkTransfer::reset()
{
    d->upload_staging_buffers.clear();

    d->pending_upload_total = 0;

    // reset command buffer and fence
    {
        VkResult ret = vkResetCommandBuffer(d->compute_command_buffer, 0);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
            return -1;
        }
    }
    {
        VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &d->compute_command_fence);
        if (ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkResetFences failed %d", ret);
            return -1;
        }
    }

    if (!vkdev->info.unified_compute_transfer_queue())
    {
        {
            VkResult ret = vkResetCommandBuffer(d->upload_command_buffer, 0);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetCommandBuffer failed %d", ret);
                return -1;
            }
        }
        {
            VkResult ret = vkResetFences(vkdev->vkdevice(), 1, &d->upload_command_fence);
            if (ret != VK_SUCCESS)
            {
                NCNN_LOGE("vkResetFences failed %d", ret);
                return -1;
            }
        }
    }

    d->begin_command_buffer();

    return 0;
}

uint64_t VkTransfer::pending_upload_total() const
{
    return d->pending_upload_total;
}

} // namespace ncnn

#endif // NCNN_VULKAN
