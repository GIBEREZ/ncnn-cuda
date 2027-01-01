// Copyright 2018 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include "allocator.h"

#include "gpu.h"
#include "pipeline.h"

#if NCNN_CUDA
#include "mat.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cublas_v2.h>
#include <cudnn.h>
#include <memory>
#include <mutex>
#if __linux__
#include <stdio.h>
#endif
#include <thread>
#endif // NCNN_CUDA

#if __ANDROID_API__ >= 26
#include <android/hardware_buffer.h>
#endif // __ANDROID_API__ >= 26

namespace ncnn {

Allocator::~Allocator()
{
}

class PoolAllocatorPrivate
{
public:
    Mutex budgets_lock;
    Mutex payouts_lock;
    unsigned int size_compare_ratio; // 0~256
    size_t size_drop_threshold;
    std::list<std::pair<size_t, void*> > budgets;
    std::list<std::pair<size_t, void*> > payouts;
};

PoolAllocator::PoolAllocator()
    : Allocator(), d(new PoolAllocatorPrivate)
{
    d->size_compare_ratio = 0;
    d->size_drop_threshold = 10;
}

PoolAllocator::~PoolAllocator()
{
    clear();

    if (!d->payouts.empty())
    {
        NCNN_LOGE("FATAL ERROR! pool allocator destroyed too early");
#if NCNN_STDIO
        std::list<std::pair<size_t, void*> >::iterator it = d->payouts.begin();
        for (; it != d->payouts.end(); ++it)
        {
            void* ptr = it->second;
            NCNN_LOGE("%p still in use", ptr);
        }
#endif
    }

    delete d;
}

PoolAllocator::PoolAllocator(const PoolAllocator&)
    : d(0)
{
}

PoolAllocator& PoolAllocator::operator=(const PoolAllocator&)
{
    return *this;
}

void PoolAllocator::clear()
{
    d->budgets_lock.lock();

    std::list<std::pair<size_t, void*> >::iterator it = d->budgets.begin();
    for (; it != d->budgets.end(); ++it)
    {
        void* ptr = it->second;
        ncnn::fastFree(ptr);
    }
    d->budgets.clear();

    d->budgets_lock.unlock();
}

void PoolAllocator::set_size_compare_ratio(float scr)
{
    if (scr < 0.f || scr > 1.f)
    {
        NCNN_LOGE("invalid size compare ratio %f", scr);
        return;
    }

    d->size_compare_ratio = (unsigned int)(scr * 256);
}

void PoolAllocator::set_size_drop_threshold(size_t threshold)
{
    d->size_drop_threshold = threshold;
}

void* PoolAllocator::fastMalloc(size_t size)
{
    d->budgets_lock.lock();

    // find free budget
    std::list<std::pair<size_t, void*> >::iterator it = d->budgets.begin(), it_max = d->budgets.begin(), it_min = d->budgets.begin();
    for (; it != d->budgets.end(); ++it)
    {
        size_t bs = it->first;

        // size_compare_ratio ~ 100%
        if (bs >= size && ((bs * d->size_compare_ratio) >> 8) <= size)
        {
            void* ptr = it->second;

            d->budgets.erase(it);

            d->budgets_lock.unlock();

            d->payouts_lock.lock();

            d->payouts.push_back(std::make_pair(bs, ptr));

            d->payouts_lock.unlock();

            return ptr;
        }

        if (bs < it_min->first)
        {
            it_min = it;
        }
        if (bs > it_max->first)
        {
            it_max = it;
        }
    }

    if (d->budgets.size() >= d->size_drop_threshold)
    {
        // All chunks in pool are not chosen. Then try to drop some outdated
        // chunks and return them to OS.
        if (it_max->first < size)
        {
            // Current query is asking for a chunk larger than any cached chunks.
            // Then remove the smallest one.
            ncnn::fastFree(it_min->second);
            d->budgets.erase(it_min);
        }
        else if (it_min->first > size)
        {
            // Current query is asking for a chunk smaller than any cached chunks.
            // Then remove the largest one.
            ncnn::fastFree(it_max->second);
            d->budgets.erase(it_max);
        }
    }

    d->budgets_lock.unlock();

    // new
    void* ptr = ncnn::fastMalloc(size);

    d->payouts_lock.lock();

    d->payouts.push_back(std::make_pair(size, ptr));

    d->payouts_lock.unlock();

    return ptr;
}

void PoolAllocator::fastFree(void* ptr)
{
    d->payouts_lock.lock();

    // return to budgets
    std::list<std::pair<size_t, void*> >::iterator it = d->payouts.begin();
    for (; it != d->payouts.end(); ++it)
    {
        if (it->second == ptr)
        {
            size_t size = it->first;

            d->payouts.erase(it);

            d->payouts_lock.unlock();

            d->budgets_lock.lock();

            d->budgets.push_back(std::make_pair(size, ptr));

            d->budgets_lock.unlock();

            return;
        }
    }

    d->payouts_lock.unlock();

    NCNN_LOGE("FATAL ERROR! pool allocator get wild %p", ptr);
    ncnn::fastFree(ptr);
}

class UnlockedPoolAllocatorPrivate
{
public:
    unsigned int size_compare_ratio; // 0~256
    size_t size_drop_threshold;
    std::list<std::pair<size_t, void*> > budgets;
    std::list<std::pair<size_t, void*> > payouts;
};

UnlockedPoolAllocator::UnlockedPoolAllocator()
    : Allocator(), d(new UnlockedPoolAllocatorPrivate)
{
    d->size_compare_ratio = 0;
    d->size_drop_threshold = 10;
}

UnlockedPoolAllocator::~UnlockedPoolAllocator()
{
    clear();

    if (!d->payouts.empty())
    {
        NCNN_LOGE("FATAL ERROR! unlocked pool allocator destroyed too early");
#if NCNN_STDIO
        std::list<std::pair<size_t, void*> >::iterator it = d->payouts.begin();
        for (; it != d->payouts.end(); ++it)
        {
            void* ptr = it->second;
            NCNN_LOGE("%p still in use", ptr);
        }
#endif
    }

    delete d;
}

UnlockedPoolAllocator::UnlockedPoolAllocator(const UnlockedPoolAllocator&)
    : d(0)
{
}

UnlockedPoolAllocator& UnlockedPoolAllocator::operator=(const UnlockedPoolAllocator&)
{
    return *this;
}

void UnlockedPoolAllocator::clear()
{
    std::list<std::pair<size_t, void*> >::iterator it = d->budgets.begin();
    for (; it != d->budgets.end(); ++it)
    {
        void* ptr = it->second;
        ncnn::fastFree(ptr);
    }
    d->budgets.clear();
}

void UnlockedPoolAllocator::set_size_compare_ratio(float scr)
{
    if (scr < 0.f || scr > 1.f)
    {
        NCNN_LOGE("invalid size compare ratio %f", scr);
        return;
    }

    d->size_compare_ratio = (unsigned int)(scr * 256);
}

void UnlockedPoolAllocator::set_size_drop_threshold(size_t threshold)
{
    d->size_drop_threshold = threshold;
}

void* UnlockedPoolAllocator::fastMalloc(size_t size)
{
    // find free budget
    std::list<std::pair<size_t, void*> >::iterator it = d->budgets.begin(), it_max = d->budgets.begin(), it_min = d->budgets.begin();
    for (; it != d->budgets.end(); ++it)
    {
        size_t bs = it->first;

        // size_compare_ratio ~ 100%
        if (bs >= size && ((bs * d->size_compare_ratio) >> 8) <= size)
        {
            void* ptr = it->second;

            d->budgets.erase(it);

            d->payouts.push_back(std::make_pair(bs, ptr));

            return ptr;
        }

        if (bs > it_max->first)
        {
            it_max = it;
        }
        if (bs < it_min->first)
        {
            it_min = it;
        }
    }

    if (d->budgets.size() >= d->size_drop_threshold)
    {
        if (it_max->first < size)
        {
            ncnn::fastFree(it_min->second);
            d->budgets.erase(it_min);
        }
        else if (it_min->first > size)
        {
            ncnn::fastFree(it_max->second);
            d->budgets.erase(it_max);
        }
    }

    // new
    void* ptr = ncnn::fastMalloc(size);

    d->payouts.push_back(std::make_pair(size, ptr));

    return ptr;
}

void UnlockedPoolAllocator::fastFree(void* ptr)
{
    // return to budgets
    std::list<std::pair<size_t, void*> >::iterator it = d->payouts.begin();
    for (; it != d->payouts.end(); ++it)
    {
        if (it->second == ptr)
        {
            size_t size = it->first;

            d->payouts.erase(it);

            d->budgets.push_back(std::make_pair(size, ptr));

            return;
        }
    }

    NCNN_LOGE("FATAL ERROR! unlocked pool allocator get wild %p", ptr);
    ncnn::fastFree(ptr);
}

#if NCNN_CUDA
CudaAllocator::CudaAllocator(const CudaDevice* _cudadev)
    : CudaAllocator(_cudadev, Custom)
{
}

CudaAllocator::CudaAllocator(const CudaDevice* _cudadev, Type _type)
    : cudadev(_cudadev), type(_type)
{
}

CudaAllocator::~CudaAllocator()
{
}

void CudaAllocator::clear()
{
}

static int allocator_device_index(const CudaDevice* cudadev)
{
    return cudadev && cudadev->is_valid() ? cudadev->info.device_index() : -1;
}

CudaAllocator* CudaAllocator::get_device_pool(int device_index)
{
    const CudaDevice* device = get_gpu_device_cuda(device_index);
    return device ? device->blob_allocator() : nullptr;
}

static void clear_cuda_allocator_fallback_error(cudaError_t error)
{
    if (error != cudaErrorMemoryAllocation && error != cudaErrorNotSupported && error != cudaErrorInvalidValue)
        return;

    if (cudaPeekAtLastError() == error)
        (void)cudaGetLastError();
}

static void destroy_handle(cublasHandle_t handle)
{
    if (!handle)
        return;
    const cublasStatus_t status = cublasDestroy(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        NCNN_LOGE("CUDA cuBLAS handle destroy failed (%d)", (int)status);
}

static void destroy_handle(cudnnHandle_t handle)
{
    if (!handle)
        return;
    const cudnnStatus_t status = cudnnDestroy(handle);
    if (status != CUDNN_STATUS_SUCCESS)
        NCNN_LOGE("CUDA cuDNN handle destroy failed: %s", cudnnGetErrorString(status));
}

class CudaBlobAllocatorPrivate
{
public:
    Mutex submission_lock;
    // 旧命令的输出可以比命令活得更久。录制时不能把它的释放操作加入下一份图。
    Mutex allocation_lock;
    ConditionVariable capture_finished;
    std::thread::id capture_thread;
    std::vector<void*> deferred_frees;
    cudaError_t release(void* ptr);

    Mutex handle_lock;
    std::atomic<cublasHandle_t> blas_handles[3] = {nullptr, nullptr, nullptr};
    std::atomic<cudnnHandle_t> cudnn_handle{nullptr};

    template<typename T, typename Create>
    int get_handle(std::atomic<T>& slot, T& handle, const Create& create)
    {
        // Publish only fully configured handles. Stream submission still owns workspace changes.
        handle = slot.load(std::memory_order_acquire);
        if (handle)
            return 0;

        MutexLockGuard guard(handle_lock);
        handle = slot.load(std::memory_order_relaxed);
        if (handle)
            return 0;

        ScopedCudaDevice scope;
        if (scope.select(device_index) != 0)
            return -1;

        T created = nullptr;
        const int ret = create(created);
        if (ret != 0)
        {
            destroy_handle(created);
            return ret;
        }
        slot.store(created, std::memory_order_release);
        handle = created;
        return 0;
    }

    int device_index;
    cudaStream_t stream;
#if CUDART_VERSION >= 11020
    cudaMemPool_t pool = nullptr;
#endif
};

CudaBlobAllocator::CudaBlobAllocator(const CudaDevice* _cudadev, cudaStream_t stream)
    : CudaAllocator(_cudadev, Blob), d(new CudaBlobAllocatorPrivate)
{
    d->device_index = allocator_device_index(cudadev);
    d->stream = stream;
    if (d->device_index < 0)
        return;

#if CUDART_VERSION >= 12080
    if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread)
    {
        int device_index = -1;
        const cudaError_t ret = cudaStreamGetDevice(stream, &device_index);
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("cudaStreamGetDevice failed: %s", cudaGetErrorString(ret));
            d->device_index = -1;
            return;
        }
        if (device_index != d->device_index)
        {
            NCNN_LOGE("CUDA stream belongs to device %d, expected %d", device_index, d->device_index);
            d->device_index = -1;
            return;
        }
    }
#endif

#if CUDART_VERSION >= 11020
    d->pool = cudadev->blob_memory_pool();
#endif
}

CudaBlobAllocator::~CudaBlobAllocator()
{
    destroy_blas_handles();
    delete d;
}

void CudaBlobAllocator::destroy_blas_handles()
{
    MutexLockGuard guard(d->handle_lock);
    if (!d->blas_handles[0] && !d->blas_handles[1] && !d->blas_handles[2] && !d->cudnn_handle)
        return;

    ScopedCudaDevice scope;
    if (scope.select(d->device_index) != 0)
        return;

    destroy_handle(d->cudnn_handle.exchange(nullptr));
    for (auto& slot : d->blas_handles)
        destroy_handle(slot.exchange(nullptr));
}

int CudaBlobAllocator::get_cublas_handle(cublasHandle_t& handle, int math_mode)
{
    int slot;
    if (math_mode == CUBLAS_DEFAULT_MATH)
        slot = 0;
    else if (math_mode == CUBLAS_PEDANTIC_MATH)
        slot = 1;
    else if (math_mode == CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)
        slot = 2;
    else
    {
        handle = nullptr;
        NCNN_LOGE("Unsupported cuBLAS math mode %d", math_mode);
        return -1;
    }

    return d->get_handle(d->blas_handles[slot], handle, [this, math_mode](cublasHandle_t& created) {
        if (!CudaDevice::can_create_cublas_handle(d->stream))
            return -1;

        cublasStatus_t status = cublasCreate(&created);
        if (status == CUBLAS_STATUS_SUCCESS && math_mode != CUBLAS_DEFAULT_MATH)
            status = cublasSetMathMode(created, static_cast<cublasMath_t>(math_mode));
        if (status == CUBLAS_STATUS_SUCCESS)
            status = cublasSetStream(created, d->stream);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("CUDA cuBLAS handle setup failed (%d)", (int)status);
            return -1;
        }
        return 0;
    });
}

int CudaBlobAllocator::get_cudnn_handle(cudnnHandle_t& handle)
{
    return d->get_handle(d->cudnn_handle, handle, [this](cudnnHandle_t& created) {
        cudaStreamCaptureStatus capture;
        const cudaError_t err = cudaStreamIsCapturing(d->stream, &capture);
        if (err != cudaSuccess)
        {
            NCNN_LOGE("CUDA cuDNN stream capture query failed: %s", cudaGetErrorString(err));
            return -1;
        }
        if (capture != cudaStreamCaptureStatusNone)
            return 1;

        cudnnStatus_t status = cudnnCreate(&created);
        if (status == CUDNN_STATUS_SUCCESS)
            status = cudnnSetStream(created, d->stream);
        if (status != CUDNN_STATUS_SUCCESS)
        {
            NCNN_LOGE("CUDA cuDNN handle setup failed: %s", cudnnGetErrorString(status));
            return -1;
        }
        return 0;
    });
}

int CudaBlobAllocator::restore_cublas_workspace(cublasHandle_t handle)
{
    MutexLockGuard guard(d->handle_lock);
    for (auto& slot : d->blas_handles)
    {
        if (slot.load(std::memory_order_relaxed) != handle)
            continue;

        // Rebinding the same stream restores the default workspace. Block new lookups until it is safe.
        slot.store(nullptr, std::memory_order_release);
        const cublasStatus_t status = cublasSetStream(handle, d->stream);
        if (status != CUBLAS_STATUS_SUCCESS)
        {
            NCNN_LOGE("CUDA cuBLAS workspace reset failed (%d)", (int)status);
            destroy_handle(handle);
            return -1;
        }
        slot.store(handle, std::memory_order_release);
        return 0;
    }
    NCNN_LOGE("CUDA cuBLAS workspace reset failed: unknown handle");
    return -1;
}

cudaStream_t CudaBlobAllocator::stream() const
{
    return d->device_index < 0 ? nullptr : d->stream;
}

Mutex& CudaBlobAllocator::submission_lock() const
{
    return d->submission_lock;
}

cudaError_t CudaBlobAllocator::begin_capture()
{
    MutexLockGuard guard(d->allocation_lock);
    const cudaError_t ret = cudaStreamBeginCapture(d->stream, cudaStreamCaptureModeThreadLocal);
    if (ret == cudaSuccess)
        d->capture_thread = std::this_thread::get_id();
    return ret;
}

cudaError_t CudaBlobAllocator::end_capture(cudaGraph_t& graph)
{
    MutexLockGuard guard(d->allocation_lock);
    cudaError_t ret = cudaStreamEndCapture(d->stream, &graph);
    d->capture_thread = std::thread::id();

    // 即使回调抛出异常或图被作废，也要在录制结束后释放来自前一轮的显存。
    for (void* ptr : d->deferred_frees)
    {
        const cudaError_t err = d->release(ptr);
        if (ret == cudaSuccess)
            ret = err;
    }
    d->deferred_frees.clear();
    d->capture_finished.broadcast();
    return ret;
}

void CudaBlobAllocator::clear()
{
#if CUDART_VERSION >= 11020
    if (!d->pool)
        return;

    const cudaError_t ret = cudaMemPoolTrimTo(d->pool, 0);
    if (ret != cudaSuccess)
        NCNN_LOGE("cudaMemPoolTrimTo failed: %s", cudaGetErrorString(ret));
#endif
}

void* CudaBlobAllocator::fastMalloc(size_t size)
{
    if (!size || d->device_index < 0)
        return 0;

    ScopedCudaDevice device_scope;
    if (device_scope.select(d->device_index) != 0)
        return 0;

    MutexLockGuard guard(d->allocation_lock);
    while (d->capture_thread != std::thread::id())
    {
        // 录制线程只允许使用预分配的工作区，其他线程可在录制结束后继续分配。
        if (d->capture_thread == std::this_thread::get_id())
        {
            NCNN_LOGE("CUDA graph capture requires a preallocated workspace");
            return 0;
        }
        d->capture_finished.wait(d->allocation_lock);
    }

    void* ptr = 0;
    cudaError_t ret;
#if CUDART_VERSION >= 11020
    if (d->pool)
        ret = cudaMallocFromPoolAsync(&ptr, size, d->pool, d->stream);
    else
#endif
        ret = cudaMalloc(&ptr, size);

    if (ret != cudaSuccess)
    {
        NCNN_LOGE("CudaBlobAllocator allocation failed on device %d: %s", d->device_index, cudaGetErrorString(ret));
        return 0;
    }

    return ptr;
}

void CudaBlobAllocator::fastFree(void* ptr)
{
    if (!ptr || d->device_index < 0)
        return;

    MutexLockGuard guard(d->allocation_lock);
    if (d->capture_thread != std::thread::id())
    {
        d->deferred_frees.push_back(ptr);
        return;
    }

    ScopedCudaDevice device_scope;
    if (device_scope.select(d->device_index) != 0)
        return;

    d->release(ptr);
}

cudaError_t CudaBlobAllocatorPrivate::release(void* ptr)
{
    cudaError_t ret;
#if CUDART_VERSION >= 11020
    if (pool)
        ret = cudaFreeAsync(ptr, stream);
    else
#endif
        ret = cudaFree(ptr);

    if (ret != cudaSuccess)
        NCNN_LOGE("CudaBlobAllocator free failed on device %d: %s", device_index, cudaGetErrorString(ret));
    return ret;
}

class CudaWeightAllocatorPrivate
{
public:
    struct Block
    {
        void* data;
        void* host;
        size_t capacity;
        size_t used;
    };

    enum Storage
    {
        Device,
        Host
    };

    void* allocate_resident(size_t size, Storage type)
    {
        std::vector<Block>& storage = blocks[type];
        if (size < block_size)
        {
            for (size_t i = storage.size(); i > 0; i--)
            {
                Block& block = storage[i - 1];
                if (size > block.capacity - block.used)
                    continue;

                void* ptr = (unsigned char*)block.data + block.used;
                block.used += size;
                return ptr;
            }
        }

        size_t capacity = size > block_size ? size : block_size;
        if (use_weights_in_disk)
        {
            if (allocated[type] >= limits[type] || size > limits[type] - allocated[type])
                return 0;

            const size_t available = limits[type] - (size_t)allocated[type];
            if (capacity > available)
                capacity = available;
        }

        ScopedCudaDevice scope;
        if (scope.select(device_index) != 0)
            return 0;

        storage.push_back(Block());
        Block& block = storage.back();
        cudaError_t ret;
        for (;;)
        {
            if (type == Device)
                ret = cudaMalloc(&block.data, capacity);
            else
                ret = cudaHostAlloc(&block.host, capacity, cudaHostAllocMapped);

            if (ret != cudaErrorMemoryAllocation || capacity == size)
                break;

            clear_cuda_allocator_fallback_error(ret);
            capacity = size;
        }

        if (ret != cudaSuccess)
        {
            storage.pop_back();
            NCNN_LOGE("CUDA %s weight allocation failed: %s", type == Device ? "device" : "host", cudaGetErrorString(ret));
            if (use_weights_in_disk || type == Host)
                clear_cuda_allocator_fallback_error(ret);
            return 0;
        }

        if (type == Host)
        {
            ret = cudaHostGetDevicePointer(&block.data, block.host, 0);
            if (ret != cudaSuccess)
            {
                NCNN_LOGE("cudaHostGetDevicePointer failed: %s", cudaGetErrorString(ret));
                clear_cuda_allocator_fallback_error(ret);
                const cudaError_t free_ret = cudaFreeHost(block.host);
                if (free_ret != cudaSuccess)
                    NCNN_LOGE("cudaFreeHost failed: %s", cudaGetErrorString(free_ret));
                storage.pop_back();
                return 0;
            }
        }

        block.capacity = capacity;
        block.used = size;
        allocated[type] += capacity;
        return block.data;
    }

    int open_file()
    {
        if (file.is_open())
            return 0;

        int pageable = 0;
        int concurrent = 0;
        cudaError_t ret = cudaDeviceGetAttribute(&pageable, cudaDevAttrPageableMemoryAccess, device_index);
        if (ret == cudaSuccess)
            ret = cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device_index);
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("query CUDA file mapping support failed: %s", cudaGetErrorString(ret));
            if (directory.empty() && !limits[0] && !limits[1])
                clear_cuda_allocator_fallback_error(ret);
            return -1;
        }
        if (!pageable || !concurrent)
        {
            NCNN_LOGE("CUDA device %d cannot directly access file-backed weights", device_index);
            return -1;
        }
        if (file.open(directory.c_str()) != 0)
        {
            NCNN_LOGE("create CUDA weight file failed");
            return -1;
        }
        return 0;
    }

    void* allocate_file(size_t size, size_t aligned_size)
    {
        if (aligned_size > (uint64_t)INT64_MAX - file_size || file_size + aligned_size > (size_t)-1)
        {
            NCNN_LOGE("CUDA weight file size overflow");
            return 0;
        }

        const uint64_t end = file_size + aligned_size;
        if (file.reserve(end) != 0)
        {
            NCNN_LOGE("reserve CUDA weight file failed");
            return 0;
        }

        mappings.push_back(TemporaryFile::Mapping());
        TemporaryFile::Mapping& mapping = mappings.back();
        if (file.map(file_size, aligned_size, mapping) != 0)
        {
            mappings.pop_back();
            NCNN_LOGE("map CUDA weight file failed");
            return 0;
        }

        if (aligned_size > size)
            memset((unsigned char*)mapping.data + size, 0, aligned_size - size);

        file_size = end;
        return mapping.data;
    }

    int device_index;
    size_t block_size;
    bool prefer_host_memory;
    bool use_weights_in_disk = false;
    size_t limits[2] = {};
    uint64_t allocated[2] = {};
    std::vector<Block> blocks[2];
    std::string directory;
    TemporaryFile file;
    std::vector<TemporaryFile::Mapping> mappings;
    uint64_t file_size = 0;
    bool file_failed = false;
    bool finalized = false;
};

CudaWeightAllocator::CudaWeightAllocator(const CudaDevice* _cudadev, bool prefer_host_memory, size_t preferred_block_size)
    : CudaAllocator(_cudadev, Weight), d(new CudaWeightAllocatorPrivate)
{
    d->device_index = allocator_device_index(cudadev);
    d->block_size = preferred_block_size;
    d->prefer_host_memory = prefer_host_memory;
}

CudaWeightAllocator::~CudaWeightAllocator()
{
    clear();
    delete d;
}

void CudaWeightAllocator::set_weight_file_directory(const char* path)
{
    d->directory = path ? path : "";
    if (!d->file.is_open())
        d->file_failed = false;
}

void CudaWeightAllocator::set_weights_in_disk(bool enable)
{
    d->use_weights_in_disk = enable;
}

void CudaWeightAllocator::set_weight_memory_limit(size_t device_memory_limit, size_t host_memory_limit)
{
    if (d->device_index >= 0 && cudadev->info.type() == 1)
    {
        if (!device_memory_limit || (host_memory_limit && host_memory_limit < device_memory_limit))
            device_memory_limit = host_memory_limit;
        host_memory_limit = 0;
    }

    d->limits[0] = device_memory_limit;
    d->limits[1] = host_memory_limit;
}

int CudaWeightAllocator::finalize_weights()
{
    if (d->file_failed)
        return -1;

    if (d->finalized)
        return 0;

    for (size_t i = 0; i < d->mappings.size(); i++)
    {
        if (TemporaryFile::flush_readonly(d->mappings[i]) != 0)
        {
            d->file_failed = true;
            NCNN_LOGE("finalize CUDA weight file failed");
            return -1;
        }
    }

    for (size_t i = 0; i < d->mappings.size(); i++)
        TemporaryFile::release_pages(d->mappings[i]);

    d->finalized = true;
    return 0;
}

void CudaWeightAllocator::get_weight_memory_usage(uint64_t& device_bytes, uint64_t& host_bytes) const
{
    device_bytes = d->allocated[0];
    host_bytes = d->allocated[1];
}

void CudaWeightAllocator::clear()
{
    for (size_t i = 0; i < d->mappings.size(); i++)
        TemporaryFile::unmap(d->mappings[i]);
    d->mappings.clear();
    d->file.close();
    d->file_size = 0;
    d->file_failed = false;
    d->finalized = false;

    if (d->blocks[0].empty() && d->blocks[1].empty())
        return;

    ScopedCudaDevice scope;
    if (scope.select(d->device_index) != 0)
        return;

    for (int type = 0; type < 2; type++)
    {
        std::vector<CudaWeightAllocatorPrivate::Block>& storage = d->blocks[type];
        for (size_t i = 0; i < storage.size(); i++)
        {
            const CudaWeightAllocatorPrivate::Block& block = storage[i];
            const cudaError_t ret = type == 0 ? cudaFree(block.data) : cudaFreeHost(block.host);
            if (ret != cudaSuccess)
                NCNN_LOGE("release CUDA weights failed: %s", cudaGetErrorString(ret));
        }
        storage.clear();
        d->allocated[type] = 0;
    }
}

void* CudaWeightAllocator::fastMalloc(size_t size)
{
    const int alignment = 256;
    if (!size || size > (size_t)-1 - (alignment - 1) || d->device_index < 0)
        return 0;

    const size_t aligned_size = alignSize(size, alignment);
    if (d->use_weights_in_disk)
    {
        if (d->limits[0])
        {
            void* ptr = d->allocate_resident(aligned_size, CudaWeightAllocatorPrivate::Device);
            if (ptr)
                return ptr;
        }
        if (d->limits[1])
        {
            void* ptr = d->allocate_resident(aligned_size, CudaWeightAllocatorPrivate::Host);
            if (ptr)
                return ptr;
        }
        if (d->finalized || d->file_failed)
            return 0;

        if (d->open_file() == 0)
        {
            void* ptr = d->allocate_file(size, aligned_size);
            if (!ptr)
                d->file_failed = true;
            return ptr;
        }

        if (!d->directory.empty() || d->limits[0] || d->limits[1])
        {
            d->file_failed = true;
            return 0;
        }

        NCNN_LOGE("CUDA disk weights unavailable, using resident weights");
        d->use_weights_in_disk = false;
    }

    if (d->prefer_host_memory)
    {
        void* ptr = d->allocate_resident(aligned_size, CudaWeightAllocatorPrivate::Host);
        if (ptr)
            return ptr;
    }

    return d->allocate_resident(aligned_size, CudaWeightAllocatorPrivate::Device);
}

void CudaWeightAllocator::fastFree(void*)
{
}

static const size_t cuda_staging_fallback = 64u * 1024 * 1024;
static const size_t cuda_staging_max = 512u * 1024 * 1024;

static size_t cuda_staging_limit(const CudaDevice* cudadev)
{
    const size_t total = cudadev && cudadev->is_valid() ? cudadev->info.hw_total_global_memory() : 0;
    if (!total)
        return cuda_staging_fallback;

    // 集成 GPU 与主机共享物理内存，预留更多空间给计算。
    return std::min(total / (cudadev->info.type() == 1 ? 64 : 32), cuda_staging_max);
}

static size_t cuda_staging_budget(size_t limit)
{
    // 最多使用当前可用物理内存的 1/32。查询失败时采用保守预算。
    uint64_t bytes = cuda_staging_fallback;
#if _WIN32
    MEMORYSTATUSEX status = {};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status))
        bytes = status.ullAvailPhys / 32;
#elif __linux__
    FILE* fp = fopen("/proc/meminfo", "r");
    if (fp)
    {
        char line[256];
        unsigned long long kb;
        while (fgets(line, sizeof(line), fp))
        {
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1)
            {
                bytes = kb * 1024 / 32;
                break;
            }
        }
        fclose(fp);
    }
#endif
    return (size_t)std::min<uint64_t>(limit, bytes);
}

class CudaPinnedPool
{
    struct Block
    {
        void* data;
        size_t capacity;
    };

    static void release(void* ptr)
    {
        const cudaError_t ret = cudaFreeHost(ptr);
        if (ret != cudaSuccess)
            NCNN_LOGE("cudaFreeHost failed: %s", cudaGetErrorString(ret));
    }

    using Allocation = std::unique_ptr<void, decltype(&release)>;
    using Clock = std::chrono::steady_clock;

public:
    CudaPinnedPool(const CudaDevice* cudadev, unsigned int _flags, size_t _max_blocks, size_t _max_bytes)
        : device_index(allocator_device_index(cudadev)), flags(_flags), max_blocks(_max_blocks), byte_limit(_max_bytes),
          budget(flags == cudaHostAllocDefault ? cuda_staging_budget(byte_limit) : byte_limit)
    {
    }

    ~CudaPinnedPool()
    {
        clear();
        for (const Block& block : active)
            release(block.data);
    }

    void clear()
    {
        std::vector<Block> discarded;
        {
            MutexLockGuard guard(lock);
            idle.swap(discarded);
            idle_bytes = 0;
        }
        for (const Block& block : discarded)
            release(block.data);
    }

    void set_size_compare_ratio(float scr)
    {
        if (!(scr >= 0.f && scr <= 1.f))
        {
            NCNN_LOGE("invalid size compare ratio %f", scr);
            return;
        }

        MutexLockGuard guard(lock);
        size_compare_ratio = (unsigned int)(scr * 256);
    }

    void* fastMalloc(size_t size, bool output = false)
    {
        if (!size || device_index < 0)
            return 0;

        {
            std::vector<Allocation> evicted;
            auto guard = lock_pool(evicted);
            // 输出占满预算后仍允许临时传输。
            if (output && (size > available() || active.size() + pending >= max_blocks))
                return 0;

            auto best = idle.end();
            for (auto it = idle.begin(); it != idle.end(); ++it)
            {
                if (it->capacity < size || (best != idle.end() && it->capacity >= best->capacity))
                    continue;
                if (((uint64_t)it->capacity * size_compare_ratio >> 8) > size)
                    continue;

                best = it;
                if (it->capacity == size)
                    break;
            }

            if (best != idle.end())
            {
                active.push_back(*best);
                active_bytes += best->capacity;
                idle_bytes -= best->capacity;
                idle.erase(best);
                return active.back().data;
            }

            // 解锁前预留容量和块数，避免并发分配重复使用同一份预算。
            if (size > (size_t)-1 - active_bytes)
                return 0;
            if (flags == cudaHostAllocDefault && idle_bytes)
                trim(available(size), max_blocks, evicted);
            active_bytes += size;
            pending++;
        }

        Allocation block(allocate(size), release);
        MutexLockGuard guard(lock);
        pending--;
        active_bytes -= size;
        if (!block || (output && size > available()))
            return 0;

        active.push_back({block.get(), size});
        active_bytes += size;
        return block.release();
    }

    void fastFree(void* ptr)
    {
        if (!ptr)
            return;

        std::vector<Allocation> evicted;
        Allocation discarded(nullptr, release);
        auto guard = lock_pool(evicted);
        auto it = std::find_if(active.rbegin(), active.rend(), [ptr](const Block& block) { return block.data == ptr; });
        if (it == active.rend())
        {
            NCNN_LOGE("CUDA staging allocator received unknown pointer %p", ptr);
            return;
        }

        // 暂存池的在用块已计入预算，权重上传池只限制空闲缓存。
        const size_t size = it->capacity;
        const bool cache = flags == cudaHostAllocDefault ? active_bytes <= budget
                                                        : idle.size() < max_blocks && size <= budget - idle_bytes;
        if (cache)
        {
            if (idle.size() == max_blocks)
                trim(budget, max_blocks - 1, evicted);
            idle.push_back(*it);
            idle_bytes += size;
        }
        else
            discarded.reset(ptr);

        *it = active.back();
        active.pop_back();
        active_bytes -= size;
    }

private:
    size_t available(size_t extra = 0) const
    {
        const size_t used = active_bytes + extra;
        return used < budget ? budget - used : 0;
    }

    // 按归还顺序淘汰空闲块，解锁后再释放页锁定内存。
    void trim(size_t bytes, size_t blocks, std::vector<Allocation>& evicted)
    {
        size_t count = 0;
        size_t kept = idle_bytes;
        while (kept > bytes || idle.size() - count > blocks)
            kept -= idle[count++].capacity;
        if (!count)
            return;

        evicted.reserve(evicted.size() + count);
        for (size_t i = 0; i < count; i++)
            evicted.emplace_back(idle[i].data, release);
        idle.erase(idle.begin(), idle.begin() + count);
        idle_bytes = kept;
    }

    std::unique_lock<Mutex> lock_pool(std::vector<Allocation>& evicted)
    {
        std::unique_lock<Mutex> guard(lock);
        if (flags == cudaHostAllocDefault && Clock::now() >= next_check)
        {
            // 查询期间其他流沿用上一次的预算。
            next_check = Clock::time_point::max();
            guard.unlock();
            const size_t updated = cuda_staging_budget(byte_limit);
            guard.lock();
            next_check = Clock::now() + std::chrono::seconds(1);
            budget = updated;
            trim(available(), max_blocks, evicted);
        }
        return guard;
    }

    void* allocate(size_t size)
    {
        ScopedCudaDevice scope;
        if (scope.select(device_index) != 0)
            return 0;

        void* ptr = 0;
        cudaError_t ret = cudaHostAlloc(&ptr, size, flags);
        if (ret == cudaErrorMemoryAllocation)
        {
            clear_cuda_allocator_fallback_error(ret);
            clear();
            ret = cudaHostAlloc(&ptr, size, flags);
        }
        if (ret != cudaSuccess)
        {
            NCNN_LOGE("cudaHostAlloc failed on device %d: %s", device_index, cudaGetErrorString(ret));
            return 0;
        }
        return ptr;
    }

    const int device_index;
    const unsigned int flags;
    const size_t max_blocks;
    const size_t byte_limit;
    size_t budget;
    Clock::time_point next_check = Clock::now() + std::chrono::seconds(1);
    Mutex lock;
    unsigned int size_compare_ratio = 192;
    size_t idle_bytes = 0;
    size_t active_bytes = 0;
    size_t pending = 0;
    std::vector<Block> idle;
    std::vector<Block> active;
};

class CudaStagingAllocatorPrivate : public Allocator
{
public:
    explicit CudaStagingAllocatorPrivate(const CudaDevice* cudadev)
        : pool(cudadev, cudaHostAllocDefault, 64, cuda_staging_limit(cudadev))
    {
    }

    // 直接回读的 Mat 需要预留尾部空间，并在最后一个引用释放时归还。
    void* fastMalloc(size_t size) override
    {
        if (size > (size_t)-1 - NCNN_MALLOC_OVERREAD)
            return 0;
        return pool.fastMalloc(size + NCNN_MALLOC_OVERREAD, true);
    }

    void fastFree(void* ptr) override
    {
        pool.fastFree(ptr);
    }

    CudaPinnedPool pool;
};

CudaStagingAllocator::CudaStagingAllocator(const CudaDevice* _cudadev)
    : CudaAllocator(_cudadev, Staging), d(new CudaStagingAllocatorPrivate(_cudadev))
{
}

CudaStagingAllocator::~CudaStagingAllocator()
{
    delete d;
}

Allocator* CudaStagingAllocator::host_allocator() const
{
    return d;
}

void CudaStagingAllocator::set_size_compare_ratio(float scr)
{
    d->pool.set_size_compare_ratio(scr);
}

void CudaStagingAllocator::clear()
{
    d->pool.clear();
}

void* CudaStagingAllocator::fastMalloc(size_t size)
{
    return d->pool.fastMalloc(size);
}

void CudaStagingAllocator::fastFree(void* ptr)
{
    d->pool.fastFree(ptr);
}

class CudaWeightStagingAllocatorPrivate : public CudaPinnedPool
{
public:
    explicit CudaWeightStagingAllocatorPrivate(const CudaDevice* cudadev)
        : CudaPinnedPool(cudadev, cudaHostAllocWriteCombined, 2, 256u * 1024 * 1024)
    {
        set_size_compare_ratio(0.f);
    }
};

CudaWeightStagingAllocator::CudaWeightStagingAllocator(const CudaDevice* _cudadev)
    : CudaAllocator(_cudadev, WeightStaging), d(new CudaWeightStagingAllocatorPrivate(_cudadev))
{
}

CudaWeightStagingAllocator::~CudaWeightStagingAllocator()
{
    delete d;
}

void CudaWeightStagingAllocator::clear()
{
    d->clear();
}

void* CudaWeightStagingAllocator::fastMalloc(size_t size)
{
    return d->fastMalloc(size);
}

void CudaWeightStagingAllocator::fastFree(void* ptr)
{
    d->fastFree(ptr);
}
#endif // NCNN_CUDA

#if NCNN_VULKAN
VkAllocator::VkAllocator(const VulkanDevice* _vkdev)
    : vkdev(_vkdev)
{
    buffer_memory_type_index = (uint32_t)-1;
    image_memory_type_index = (uint32_t)-1;
    reserved_type_index = (uint32_t)-1;
    mappable = false;
    coherent = false;
    cached = false;
}

VkAllocator::~VkAllocator()
{
    clear();
}

void VkAllocator::clear()
{
}

static inline size_t round_up(size_t n, size_t multiple)
{
    return (n + multiple - 1) / multiple * multiple;
}

static inline size_t round_down(size_t n, size_t multiple)
{
    return n / multiple * multiple;
}

int VkAllocator::flush(VkBufferMemory* ptr)
{
    if (vkdev && ptr->memory_type_index != (uint32_t)-1)
    {
        if (vkdev->is_coherent(ptr->memory_type_index))
            return 0;
    }
    else if (coherent)
        return 0;

    VkMappedMemoryRange mappedMemoryRange;
    mappedMemoryRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mappedMemoryRange.pNext = 0;
    mappedMemoryRange.memory = ptr->memory;
    mappedMemoryRange.offset = round_down(ptr->offset, vkdev->info.non_coherent_atom_size());
    mappedMemoryRange.size = round_up(ptr->offset + ptr->capacity, vkdev->info.non_coherent_atom_size()) - mappedMemoryRange.offset;

    VkResult ret = vkFlushMappedMemoryRanges(vkdev->vkdevice(), 1, &mappedMemoryRange);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkFlushMappedMemoryRanges failed %d", ret);
        return -1;
    }

    return 0;
}

int VkAllocator::invalidate(VkBufferMemory* ptr)
{
    if (vkdev && ptr->memory_type_index != (uint32_t)-1)
    {
        if (vkdev->is_coherent(ptr->memory_type_index))
            return 0;
    }
    else if (coherent)
        return 0;

    VkMappedMemoryRange mappedMemoryRange;
    mappedMemoryRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mappedMemoryRange.pNext = 0;
    mappedMemoryRange.memory = ptr->memory;
    mappedMemoryRange.offset = round_down(ptr->offset, vkdev->info.non_coherent_atom_size());
    mappedMemoryRange.size = round_up(ptr->offset + ptr->capacity, vkdev->info.non_coherent_atom_size()) - mappedMemoryRange.offset;

    VkResult ret = vkInvalidateMappedMemoryRanges(vkdev->vkdevice(), 1, &mappedMemoryRange);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkInvalidateMappedMemoryRanges failed %d", ret);
        return -1;
    }

    return 0;
}

VkBuffer VkAllocator::create_buffer(size_t size, VkBufferUsageFlags usage)
{
    VkBufferCreateInfo bufferCreateInfo;
    bufferCreateInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferCreateInfo.pNext = 0;
    bufferCreateInfo.flags = 0;
    bufferCreateInfo.size = size;
    bufferCreateInfo.usage = usage;
    bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bufferCreateInfo.queueFamilyIndexCount = 0;
    bufferCreateInfo.pQueueFamilyIndices = 0;

    VkBuffer buffer = 0;
    VkResult ret = vkCreateBuffer(vkdev->vkdevice(), &bufferCreateInfo, 0, &buffer);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateBuffer failed %d", ret);
        return 0;
    }

    return buffer;
}

VkBuffer VkAllocator::create_import_host_buffer(size_t size, VkBufferUsageFlags usage)
{
    VkExternalMemoryBufferCreateInfo externalMemoryBufferCreateInfo;
    externalMemoryBufferCreateInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    externalMemoryBufferCreateInfo.pNext = 0;
    externalMemoryBufferCreateInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bufferCreateInfo;
    bufferCreateInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferCreateInfo.pNext = &externalMemoryBufferCreateInfo;
    bufferCreateInfo.flags = 0;
    bufferCreateInfo.size = size;
    bufferCreateInfo.usage = usage;
    bufferCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bufferCreateInfo.queueFamilyIndexCount = 0;
    bufferCreateInfo.pQueueFamilyIndices = 0;

    VkBuffer buffer = 0;
    VkResult ret = vkCreateBuffer(vkdev->vkdevice(), &bufferCreateInfo, 0, &buffer);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateBuffer failed %d", ret);
        return 0;
    }

    return buffer;
}

VkDeviceMemory VkAllocator::allocate_memory(size_t size, uint32_t memory_type_index)
{
    VkMemoryAllocateInfo memoryAllocateInfo;
    memoryAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memoryAllocateInfo.pNext = 0;
    memoryAllocateInfo.allocationSize = size;
    memoryAllocateInfo.memoryTypeIndex = memory_type_index;

    VkDeviceMemory memory = 0;
    VkResult ret = vkAllocateMemory(vkdev->vkdevice(), &memoryAllocateInfo, 0, &memory);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkAllocateMemory failed %d", ret);
        return 0;
    }

    return memory;
}

VkDeviceMemory VkAllocator::allocate_dedicated_memory(size_t size, uint32_t memory_type_index, VkImage image, VkBuffer buffer)
{
    VkMemoryAllocateInfo memoryAllocateInfo;
    memoryAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memoryAllocateInfo.pNext = 0;
    memoryAllocateInfo.allocationSize = size;
    memoryAllocateInfo.memoryTypeIndex = memory_type_index;

    VkMemoryDedicatedAllocateInfoKHR memoryDedicatedAllocateInfo;
    memoryDedicatedAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO_KHR;
    memoryDedicatedAllocateInfo.pNext = 0;
    memoryDedicatedAllocateInfo.image = image;
    memoryDedicatedAllocateInfo.buffer = buffer;
    memoryAllocateInfo.pNext = &memoryDedicatedAllocateInfo;

    VkDeviceMemory memory = 0;
    VkResult ret = vkAllocateMemory(vkdev->vkdevice(), &memoryAllocateInfo, 0, &memory);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkAllocateMemory failed %d", ret);
        return 0;
    }

    return memory;
}

VkDeviceMemory VkAllocator::allocate_import_host_memory(size_t size, uint32_t memory_type_index, void* host_ptr)
{
    VkMemoryAllocateInfo memoryAllocateInfo;
    memoryAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memoryAllocateInfo.pNext = 0;
    memoryAllocateInfo.allocationSize = size;
    memoryAllocateInfo.memoryTypeIndex = memory_type_index;

    VkImportMemoryHostPointerInfoEXT importMemoryHostPointerInfo;
    importMemoryHostPointerInfo.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    importMemoryHostPointerInfo.pNext = 0;
    importMemoryHostPointerInfo.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    importMemoryHostPointerInfo.pHostPointer = host_ptr;
    memoryAllocateInfo.pNext = &importMemoryHostPointerInfo;

    VkDeviceMemory memory = 0;
    VkResult ret = vkAllocateMemory(vkdev->vkdevice(), &memoryAllocateInfo, 0, &memory);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkAllocateMemory failed %d", ret);
        return 0;
    }

    return memory;
}

VkImage VkAllocator::create_image(int width, int height, int depth, VkFormat format, VkImageTiling tiling, VkImageUsageFlags usage)
{
    VkImageCreateInfo imageCreateInfo;
    imageCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    imageCreateInfo.pNext = 0;
    imageCreateInfo.flags = 0;
    imageCreateInfo.imageType = VK_IMAGE_TYPE_3D;
    imageCreateInfo.format = format;
    imageCreateInfo.extent.width = width;
    imageCreateInfo.extent.height = height;
    imageCreateInfo.extent.depth = depth;
    imageCreateInfo.mipLevels = 1;
    imageCreateInfo.arrayLayers = 1;
    imageCreateInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageCreateInfo.tiling = tiling;
    imageCreateInfo.usage = usage;
    imageCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageCreateInfo.queueFamilyIndexCount = 0;
    imageCreateInfo.pQueueFamilyIndices = 0;
    imageCreateInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage image;
    VkResult ret = vkCreateImage(vkdev->vkdevice(), &imageCreateInfo, 0, &image);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateImage failed %d %d %d %d %d %d %d", ret, width, height, depth, format, tiling, usage);
        return 0;
    }

    return image;
}

VkImageView VkAllocator::create_imageview(VkImage image, VkFormat format)
{
    VkImageViewCreateInfo imageViewCreateInfo;
    imageViewCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    imageViewCreateInfo.pNext = 0;
    imageViewCreateInfo.flags = 0;
    imageViewCreateInfo.image = image;
    imageViewCreateInfo.viewType = VK_IMAGE_VIEW_TYPE_3D;
    imageViewCreateInfo.format = format;
    imageViewCreateInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    imageViewCreateInfo.subresourceRange.baseMipLevel = 0;
    imageViewCreateInfo.subresourceRange.levelCount = 1;
    imageViewCreateInfo.subresourceRange.baseArrayLayer = 0;
    imageViewCreateInfo.subresourceRange.layerCount = 1;

    VkImageView imageview;
    VkResult ret = vkCreateImageView(vkdev->vkdevice(), &imageViewCreateInfo, 0, &imageview);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateImageView failed %d", ret);
        return 0;
    }

    return imageview;
}

static inline size_t least_common_multiple(size_t a, size_t b)
{
    if (a == b)
        return a;

    if (a > b)
        return least_common_multiple(b, a);

    size_t lcm = b;
    while (lcm % a != 0)
    {
        lcm += b;
    }

    return lcm;
}

// fastMalloc() with alignment parameter and no malloc overread
static void* fastMalloc_with_alignment(size_t size, size_t alignment)
{
#if _MSC_VER
    return _aligned_malloc(size, alignment);
#elif ((defined(__unix__) || defined(__APPLE__)) && !defined(__ANDROID__)) || (__ANDROID__ && __ANDROID_API__ >= 17)
    void* ptr = 0;
    if (posix_memalign(&ptr, alignment, size))
        ptr = 0;
    return ptr;
#elif __ANDROID__ && __ANDROID_API__ < 17
    return memalign(alignment, size);
#else
    unsigned char* udata = (unsigned char*)malloc(size + sizeof(void*) + alignment);
    if (!udata)
        return 0;
    unsigned char** adata = alignPtr((unsigned char**)udata + 1, alignment);
    adata[-1] = udata;
    return adata;
#endif
}

class VkBlobAllocatorPrivate
{
public:
    size_t block_size;
    size_t buffer_offset_alignment;
    size_t bind_memory_offset_alignment;
    std::vector<std::list<std::pair<size_t, size_t> > > buffer_budgets;
    std::vector<VkBufferMemory*> buffer_blocks;
    std::vector<std::list<std::pair<size_t, size_t> > > image_memory_budgets;
    std::vector<VkDeviceMemory> image_memory_blocks;
};

VkBlobAllocator::VkBlobAllocator(const VulkanDevice* _vkdev, size_t preferred_block_size)
    : VkAllocator(_vkdev), d(new VkBlobAllocatorPrivate)
{
    d->buffer_offset_alignment = vkdev->info.buffer_offset_alignment();
    d->bind_memory_offset_alignment = vkdev->info.buffer_image_granularity();

    if (vkdev->info.type() == 1)
    {
        // on integrated gpu, there may be device local only memory too, eg. AMD APU
        // assuming larger alignment always keeps us safe :)

        // least common multiple for memory_map_alignment and buffer_offset_alignment and non_coherent_atom_size
        d->buffer_offset_alignment = least_common_multiple(d->buffer_offset_alignment, vkdev->info.memory_map_alignment());
        d->buffer_offset_alignment = least_common_multiple(d->buffer_offset_alignment, vkdev->info.non_coherent_atom_size());
    }

    if (vkdev->info.support_VK_KHR_robustness2() || vkdev->info.support_VK_EXT_robustness2())
    {
        size_t robust_storage_buffer_access_size_alignment = vkdev->info.queryRobustness2Properties().robustStorageBufferAccessSizeAlignment;
        d->buffer_offset_alignment = least_common_multiple(d->buffer_offset_alignment, robust_storage_buffer_access_size_alignment);
    }

    d->block_size = alignSize(preferred_block_size, d->buffer_offset_alignment);
}

VkBlobAllocator::~VkBlobAllocator()
{
    clear();

    delete d;
}

VkBlobAllocator::VkBlobAllocator(const VkBlobAllocator&)
    : VkAllocator(0), d(0)
{
}

VkBlobAllocator& VkBlobAllocator::operator=(const VkBlobAllocator&)
{
    return *this;
}

void VkBlobAllocator::clear()
{
    //     NCNN_LOGE("VkBlobAllocator %lu", buffer_blocks.size());

    for (size_t i = 0; i < d->buffer_blocks.size(); i++)
    {
        VkBufferMemory* ptr = d->buffer_blocks[i];

        //         std::list< std::pair<size_t, size_t> >::iterator it = buffer_budgets[i].begin();
        //         while (it != buffer_budgets[i].end())
        //         {
        //             NCNN_LOGE("VkBlobAllocator budget %p %lu %lu", ptr->buffer, it->first, it->second);
        //             it++;
        //         }

        if (mappable)
            vkUnmapMemory(vkdev->vkdevice(), ptr->memory);

        vkDestroyBuffer(vkdev->vkdevice(), ptr->buffer, 0);
        vkFreeMemory(vkdev->vkdevice(), ptr->memory, 0);

        delete ptr;
    }
    d->buffer_blocks.clear();

    d->buffer_budgets.clear();

    for (size_t i = 0; i < d->image_memory_blocks.size(); i++)
    {
        VkDeviceMemory memory = d->image_memory_blocks[i];

        //         std::list< std::pair<size_t, size_t> >::iterator it = d->image_memory_budgets[i].begin();
        //         while (it != d->image_memory_budgets[i].end())
        //         {
        //             NCNN_LOGE("VkBlobAllocator budget %p %lu %lu", memory, it->first, it->second);
        //             it++;
        //         }

        vkFreeMemory(vkdev->vkdevice(), memory, 0);
    }
    d->image_memory_blocks.clear();

    d->image_memory_budgets.clear();
}

VkBufferMemory* VkBlobAllocator::fastMalloc(size_t size)
{
    size_t aligned_size = alignSize(size, d->buffer_offset_alignment);

    const int buffer_block_count = d->buffer_blocks.size();

    // find first spare space in buffer_blocks
    for (int i = 0; i < buffer_block_count; i++)
    {
        std::list<std::pair<size_t, size_t> >::iterator it = d->buffer_budgets[i].begin();
        while (it != d->buffer_budgets[i].end())
        {
            size_t budget_size = it->second;
            if (budget_size < aligned_size)
            {
                it++;
                continue;
            }

            // return sub buffer
            VkBufferMemory* ptr = new VkBufferMemory;

            ptr->buffer = d->buffer_blocks[i]->buffer;
            ptr->offset = it->first;
            ptr->memory = d->buffer_blocks[i]->memory;
            ptr->capacity = aligned_size;
            ptr->mapped_ptr = d->buffer_blocks[i]->mapped_ptr;
            ptr->memory_type_index = d->buffer_blocks[i]->memory_type_index;
            // the spare range may still be accessed by recorded commands of its previous owner
            ptr->access_flags = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            ptr->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            ptr->storage_type = 0;

            // adjust buffer_budgets
            if (budget_size == aligned_size)
            {
                d->buffer_budgets[i].erase(it);
            }
            else
            {
                it->first += aligned_size;
                it->second -= aligned_size;
            }

            //             NCNN_LOGE("VkBlobAllocator M %p +%lu %lu", ptr->buffer, ptr->offset, ptr->capacity);

            return ptr;
        }
    }

    size_t new_block_size = std::max(d->block_size, aligned_size);

    // create new block
    VkBufferMemory* block = new VkBufferMemory;

    block->buffer = create_buffer(new_block_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    block->offset = 0;

    // TODO respect VK_KHR_dedicated_allocation ?

    VkMemoryRequirements memoryRequirements;
    vkGetBufferMemoryRequirements(vkdev->vkdevice(), block->buffer, &memoryRequirements);

    // setup memory type and alignment
    if (buffer_memory_type_index == (uint32_t)-1)
    {
        if (vkdev->info.type() == 1)
        {
            // integrated gpu, prefer unified memory
            buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

            // on amd integrated gpu, there is a faster and larger device-only heap
            uint32_t device_local_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
            uint32_t buffer_heap_index = memory_properties.memoryTypes[buffer_memory_type_index].heapIndex;
            uint32_t device_local_heap_index = memory_properties.memoryTypes[device_local_memory_type_index].heapIndex;
            if (device_local_heap_index < buffer_heap_index && memory_properties.memoryHeaps[device_local_heap_index].size > memory_properties.memoryHeaps[buffer_heap_index].size)
            {
                buffer_memory_type_index = device_local_memory_type_index;
            }
        }
        else
        {
            // discrete gpu, device local
            buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        }

        mappable = vkdev->is_mappable(buffer_memory_type_index);
        coherent = vkdev->is_coherent(buffer_memory_type_index);
        cached = vkdev->is_cached(buffer_memory_type_index);
    }

    block->memory = allocate_memory(memoryRequirements.size, buffer_memory_type_index);
    if (!block->memory)
    {
        vkDestroyBuffer(vkdev->vkdevice(), block->buffer, 0);
        delete block;
        return 0;
    }

    // ignore memoryRequirements.alignment as we always bind at zero offset
    vkBindBufferMemory(vkdev->vkdevice(), block->buffer, block->memory, 0);

    block->mapped_ptr = 0;
    if (mappable)
    {
        vkMapMemory(vkdev->vkdevice(), block->memory, 0, new_block_size, 0, &block->mapped_ptr);
    }

    block->memory_type_index = buffer_memory_type_index;
    block->storage_type = 0;

    d->buffer_blocks.push_back(block);

    // return sub buffer
    VkBufferMemory* ptr = new VkBufferMemory;

    ptr->buffer = block->buffer;
    ptr->offset = 0;
    ptr->memory = block->memory;
    ptr->capacity = aligned_size;
    ptr->mapped_ptr = block->mapped_ptr;
    ptr->memory_type_index = block->memory_type_index;
    ptr->access_flags = 0;
    ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    ptr->storage_type = 0;

    // adjust buffer_budgets
    std::list<std::pair<size_t, size_t> > budget;
    if (new_block_size > aligned_size)
    {
        budget.push_back(std::make_pair(aligned_size, new_block_size - aligned_size));
    }
    d->buffer_budgets.push_back(budget);

    //     NCNN_LOGE("VkBlobAllocator M %p +%lu %lu", ptr->buffer, ptr->offset, ptr->capacity);

    return ptr;
}

void VkBlobAllocator::fastFree(VkBufferMemory* ptr)
{
    //     NCNN_LOGE("VkBlobAllocator F %p +%lu %lu", ptr->buffer, ptr->offset, ptr->capacity);

    const int buffer_block_count = d->buffer_blocks.size();

    int block_index = -1;
    for (int i = 0; i < buffer_block_count; i++)
    {
        if (d->buffer_blocks[i]->buffer == ptr->buffer && d->buffer_blocks[i]->memory == ptr->memory)
        {
            block_index = i;
            break;
        }
    }

    if (block_index == -1)
    {
        NCNN_LOGE("FATAL ERROR! unlocked VkBlobAllocator get wild %p", ptr->buffer);

        delete ptr;

        return;
    }

    // merge
    std::list<std::pair<size_t, size_t> >::iterator it_merge_left = d->buffer_budgets[block_index].end();
    std::list<std::pair<size_t, size_t> >::iterator it_merge_right = d->buffer_budgets[block_index].end();
    std::list<std::pair<size_t, size_t> >::iterator it = d->buffer_budgets[block_index].begin();
    for (; it != d->buffer_budgets[block_index].end(); it++)
    {
        if (it->first + it->second == ptr->offset)
        {
            it_merge_left = it;
        }
        else if (ptr->offset + ptr->capacity == it->first)
        {
            it_merge_right = it;
        }
    }

    if (it_merge_left != d->buffer_budgets[block_index].end() && it_merge_right != d->buffer_budgets[block_index].end())
    {
        it_merge_left->second = it_merge_right->first + it_merge_right->second - it_merge_left->first;
        d->buffer_budgets[block_index].erase(it_merge_right);
    }
    else if (it_merge_left != d->buffer_budgets[block_index].end())
    {
        it_merge_left->second = ptr->offset + ptr->capacity - it_merge_left->first;
    }
    else if (it_merge_right != d->buffer_budgets[block_index].end())
    {
        it_merge_right->second = it_merge_right->first + it_merge_right->second - ptr->offset;
        it_merge_right->first = ptr->offset;
    }
    else
    {
        if (ptr->offset == 0)
        {
            // chain leading block
            d->buffer_budgets[block_index].push_front(std::make_pair(ptr->offset, ptr->capacity));
        }
        else
        {
            d->buffer_budgets[block_index].push_back(std::make_pair(ptr->offset, ptr->capacity));
        }
    }

    delete ptr;
}

VkImageMemory* VkBlobAllocator::fastMalloc(int w, int h, int c, size_t elemsize, int elempack)
{
    if (elempack != 1 && elempack != 4 && elempack != 8)
    {
        NCNN_LOGE("elempack must be 1 4 8");
        return 0;
    }

    // resolve format
    VkFormat format = VK_FORMAT_UNDEFINED;

    if (elemsize / elempack == 4)
    {
        // fp32
        if (elempack == 1) format = VK_FORMAT_R32_SFLOAT;
        if (elempack == 4) format = VK_FORMAT_R32G32B32A32_SFLOAT;
        if (elempack == 8) format = VK_FORMAT_R32G32B32A32_SFLOAT;
    }
    if (elemsize / elempack == 2)
    {
        // fp16
        if (elempack == 1) format = VK_FORMAT_R16_SFLOAT;
        if (elempack == 4) format = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (elempack == 8) format = VK_FORMAT_R16G16B16A16_SFLOAT;
    }
    if (elemsize / elempack == 1)
    {
        // int8
        if (elempack == 1) format = VK_FORMAT_R8_SINT;
        if (elempack == 4) format = VK_FORMAT_R8G8B8A8_SINT;
        if (elempack == 8) format = VK_FORMAT_R8G8B8A8_SINT;
    }

    // resolve image width height depth
    int width = w;
    int height = h;
    int depth = c;

    // large elempack spills on image w
    if (elempack == 8) width *= 2;

    if (width > (int)vkdev->info.max_image_dimension_3d() || height > (int)vkdev->info.max_image_dimension_3d() || depth > (int)vkdev->info.max_image_dimension_3d())
    {
        NCNN_LOGE("image dimension too large %d %d %d > %d", width, height, depth, (int)vkdev->info.max_image_dimension_3d());
        return 0;
    }

    VkImageMemory* ptr = new VkImageMemory;

    ptr->image = create_image(width, height, depth, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    ptr->width = width;
    ptr->height = height;
    ptr->depth = depth;
    ptr->format = format;

    // TODO respect VK_KHR_dedicated_allocation ?
    VkMemoryRequirements memoryRequirements;
    vkGetImageMemoryRequirements(vkdev->vkdevice(), ptr->image, &memoryRequirements);

    const size_t size = memoryRequirements.size;
    const size_t alignment = std::max((size_t)memoryRequirements.alignment, d->bind_memory_offset_alignment);

    size_t aligned_size = alignSize(size, alignment);

    const int image_memory_block_count = d->image_memory_blocks.size();

    // find first spare space in image_memory_blocks
    for (int i = 0; i < image_memory_block_count; i++)
    {
#if __APPLE__
        // HACK moltenvk v1.2.3 is unhappy for image binding with offset  :(
        break;
#endif

        std::list<std::pair<size_t, size_t> >::iterator it = d->image_memory_budgets[i].begin();
        while (it != d->image_memory_budgets[i].end())
        {
            // we cannot use it->first directly for base offset alignment
            size_t bind_base_offset = it->first;
            size_t bind_offset = alignSize(bind_base_offset, alignment);
            size_t budget_size = it->second;
            if (budget_size < aligned_size + (bind_offset - bind_base_offset))
            {
                it++;
                continue;
            }

            // bind at memory offset
            ptr->memory = d->image_memory_blocks[i];
            ptr->bind_offset = bind_offset;
            ptr->bind_capacity = aligned_size;

            vkBindImageMemory(vkdev->vkdevice(), ptr->image, ptr->memory, ptr->bind_offset);

            // do not allow host access to optimal tiling image
            ptr->mapped_ptr = 0;
            ptr->memory_type_index = image_memory_type_index;

            ptr->imageview = create_imageview(ptr->image, format);

            // the spare range may still be accessed by recorded commands of its previous owner
            ptr->access_flags = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            ptr->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            ptr->stage_flags = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
            ptr->command_refcount = 0;

            if (bind_base_offset != bind_offset)
            {
                // NOTE there is small offset inside bind_base_offset and bind_offset
                // adjust ptr->bind_offset and ptr->bind_capacity after vkBindImageMemory
                // so that memory management could be easier
                aligned_size += (bind_offset - bind_base_offset);

                ptr->bind_offset = bind_base_offset;
                ptr->bind_capacity = aligned_size;
            }

            // adjust image_memory_budgets
            if (budget_size == aligned_size)
            {
                d->image_memory_budgets[i].erase(it);
            }
            else
            {
                it->first += aligned_size;
                it->second -= aligned_size;
            }

            //             NCNN_LOGE("VkBlobAllocator M %p +%lu %lu", ptr->memory, ptr->bind_offset, ptr->bind_capacity);

            return ptr;
        }
    }

    // setup memory type and alignment
    if (image_memory_type_index == (uint32_t)-1)
    {
        if (vkdev->info.type() == 1)
        {
            // integrated gpu, prefer unified memory
            image_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

            // on amd integrated gpu, there is a faster and larger device-only heap
            uint32_t device_local_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
            const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
            uint32_t buffer_heap_index = memory_properties.memoryTypes[image_memory_type_index].heapIndex;
            uint32_t device_local_heap_index = memory_properties.memoryTypes[device_local_memory_type_index].heapIndex;
            if (device_local_heap_index < buffer_heap_index && memory_properties.memoryHeaps[device_local_heap_index].size > memory_properties.memoryHeaps[buffer_heap_index].size)
            {
                image_memory_type_index = device_local_memory_type_index;
            }
        }
        else
        {
            // discrete gpu, device local
            image_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        }

        mappable = vkdev->is_mappable(image_memory_type_index);
        coherent = vkdev->is_coherent(image_memory_type_index);
        cached = vkdev->is_cached(image_memory_type_index);
    }

    // create new block
    size_t new_block_size = std::max(d->block_size, aligned_size);

#if __APPLE__
    // HACK moltenvk v1.2.3 is unhappy for image binding with offset
    // always ignore block size for smaller memory footprint :(
    new_block_size = aligned_size;
#endif

    // bind at memory offset
    ptr->memory = allocate_memory(new_block_size, image_memory_type_index);
    if (!ptr->memory)
    {
        vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);
        delete ptr;
        return 0;
    }
    ptr->bind_offset = 0;
    ptr->bind_capacity = aligned_size;

    // ignore memoryRequirements2.memoryRequirements.alignment as we always bind at zero offset
    vkBindImageMemory(vkdev->vkdevice(), ptr->image, ptr->memory, ptr->bind_offset);

    // do not allow host access to optimal tiling image
    ptr->mapped_ptr = 0;
    ptr->memory_type_index = image_memory_type_index;

    ptr->imageview = create_imageview(ptr->image, format);

    ptr->access_flags = 0;
    ptr->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    ptr->command_refcount = 0;

    // adjust image_memory_budgets
    d->image_memory_blocks.push_back(ptr->memory);

    std::list<std::pair<size_t, size_t> > budget;
    if (new_block_size > aligned_size)
    {
        budget.push_back(std::make_pair(aligned_size, new_block_size - aligned_size));
    }
    d->image_memory_budgets.push_back(budget);

    //     NCNN_LOGE("VkBlobAllocator M %p +%lu %lu", ptr->memory, ptr->bind_offset, ptr->bind_capacity);

    return ptr;
}

void VkBlobAllocator::fastFree(VkImageMemory* ptr)
{
    //     NCNN_LOGE("VkBlobAllocator F %p +%lu %lu", ptr->memory, ptr->bind_offset, ptr->bind_capacity);

    const int image_memory_block_count = d->image_memory_blocks.size();

    int block_index = -1;
    for (int i = 0; i < image_memory_block_count; i++)
    {
        if (d->image_memory_blocks[i] == ptr->memory)
        {
            block_index = i;
            break;
        }
    }

    if (block_index == -1)
    {
        NCNN_LOGE("FATAL ERROR! unlocked VkBlobAllocator get wild %p", ptr->memory);

        if (!ptr->command_refcount)
        {
            vkDestroyImageView(vkdev->vkdevice(), ptr->imageview, 0);
            vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);

            delete ptr;
        }

        return;
    }

    // merge
    std::list<std::pair<size_t, size_t> >::iterator it_merge_left = d->image_memory_budgets[block_index].end();
    std::list<std::pair<size_t, size_t> >::iterator it_merge_right = d->image_memory_budgets[block_index].end();
    std::list<std::pair<size_t, size_t> >::iterator it = d->image_memory_budgets[block_index].begin();
    for (; it != d->image_memory_budgets[block_index].end(); it++)
    {
        if (it->first + it->second == ptr->bind_offset)
        {
            it_merge_left = it;
        }
        else if (ptr->bind_offset + ptr->bind_capacity == it->first)
        {
            it_merge_right = it;
        }
    }

    if (it_merge_left != d->image_memory_budgets[block_index].end() && it_merge_right != d->image_memory_budgets[block_index].end())
    {
        it_merge_left->second = it_merge_right->first + it_merge_right->second - it_merge_left->first;
        d->image_memory_budgets[block_index].erase(it_merge_right);
    }
    else if (it_merge_left != d->image_memory_budgets[block_index].end())
    {
        it_merge_left->second = ptr->bind_offset + ptr->bind_capacity - it_merge_left->first;
    }
    else if (it_merge_right != d->image_memory_budgets[block_index].end())
    {
        it_merge_right->second = it_merge_right->first + it_merge_right->second - ptr->bind_offset;
        it_merge_right->first = ptr->bind_offset;
    }
    else
    {
        if (ptr->bind_offset == 0)
        {
            // chain leading block
            d->image_memory_budgets[block_index].push_front(std::make_pair(ptr->bind_offset, ptr->bind_capacity));
        }
        else
        {
            d->image_memory_budgets[block_index].push_back(std::make_pair(ptr->bind_offset, ptr->bind_capacity));
        }
    }

    if (!ptr->command_refcount)
    {
        vkDestroyImageView(vkdev->vkdevice(), ptr->imageview, 0);
        vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);

        delete ptr;
    }
}

static inline bool is_unified_weight_memory(const VulkanDevice* vkdev)
{
    // validate mapped device-local memory against the actual buffer requirements when allocating
    return vkdev->info.type() == 1 || vkdev->info.type() == 3;
}

class WeightFile
{
public:
    WeightFile();
    ~WeightFile();

    void set_directory(const char* path);
    bool has_directory() const;
    int open();
    void clear();
    int reserve(size_t size, size_t alignment, void*& data);
    int finalize();

private:
    WeightFile(const WeightFile&);
    WeightFile& operator=(const WeightFile&);

private:
    std::string directory;
    TemporaryFile file;
    bool open_failed;
    uint64_t file_size;
    std::vector<TemporaryFile::Mapping> mappings;
};

WeightFile::WeightFile()
{
    open_failed = false;
    file_size = 0;
}

WeightFile::~WeightFile()
{
    clear();
}

void WeightFile::set_directory(const char* path)
{
    directory.clear();
    if (path)
        directory = path;

    open_failed = false;
}

bool WeightFile::has_directory() const
{
    return !directory.empty();
}

int WeightFile::open()
{
    if (file.is_open())
        return 0;

    // do not retry and log again for every weight
    if (open_failed)
        return -1;

    int ret = file.open(directory.c_str());
    if (ret != 0)
    {
        NCNN_LOGE("create weight file failed");
        open_failed = true;
    }

    return ret;
}

void WeightFile::clear()
{
    for (size_t i = 0; i < mappings.size(); i++)
    {
        TemporaryFile::unmap(mappings[i]);
    }
    mappings.clear();

    file.close();
    open_failed = false;
    file_size = 0;
}

int WeightFile::reserve(size_t size, size_t alignment, void*& data)
{
    data = 0;

    uint64_t padding = (alignment - file_size % alignment) % alignment;
    uint64_t offset = file_size + padding;
    uint64_t end = offset + size;

    int ret = file.reserve(end);
    if (ret != 0)
        return ret;

    TemporaryFile::Mapping m;
    ret = file.map(offset, size, m);
    if (ret != 0)
        return ret;

    // each view remains at the same address while later allocations grow the file
    mappings.push_back(m);
    file_size = end;
    data = m.data;

    return 0;
}

int WeightFile::finalize()
{
    for (size_t i = 0; i < mappings.size(); i++)
    {
        int ret = TemporaryFile::flush_readonly(mappings[i]);
        if (ret != 0)
        {
            NCNN_LOGE("finalize weight file failed");
            return ret;
        }
    }

    for (size_t i = 0; i < mappings.size(); i++)
    {
        TemporaryFile::release_pages(mappings[i]);
    }

    return 0;
}

// allocator owns backing blocks, VkMat owns views
class VkWeightBufferMemory : public VkBufferMemory
{
public:
    VkWeightBufferMemory()
    {
        file_index = (size_t)-1;
    }

    size_t file_index;
};

class VkWeightAllocatorPrivate
{
public:
    explicit VkWeightAllocatorPrivate(VkWeightAllocator* _allocator);

    size_t weight_buffer_size_limit(bool host) const;
    int create_weight_buffer(size_t size, bool host, VkBuffer* buffer, VkMemoryRequirements* memoryRequirements) const;
    int query_weight_buffer_memory_size(size_t size, bool host, size_t* allocation_size) const;
    int fit_weight_buffer_size(size_t memory_limit, bool host, size_t* capacity) const;
    int allocate_cpu_memory(size_t size, size_t memory_limit, VkBufferMemory** ptr);
    int allocate_resident(size_t size, int storage_type, VkBufferMemory** ptr);

public:
    VkWeightAllocator* const allocator;

    size_t block_size;
    size_t buffer_offset_alignment;
    size_t host_import_alignment;
    size_t bind_memory_offset_alignment;
    std::vector<size_t> buffer_block_free_spaces;
    std::vector<VkBufferMemory*> buffer_blocks;
    std::vector<VkBufferMemory*> dedicated_buffer_blocks;
    std::vector<size_t> image_memory_block_free_spaces;
    std::vector<VkDeviceMemory> image_memory_blocks;
    std::vector<VkDeviceMemory> dedicated_image_memory_blocks;

    bool prefer_host_memory;
    bool use_weights_in_disk;
    WeightFile file;
    std::vector<VkBufferMemory*> file_weights;
    bool finalized;
    size_t memory_limits[2];
    uint64_t allocated_sizes[2];
    std::vector<VkBufferMemory*> resident_blocks[2];
    size_t resident_free[2];
    // allocation failed, later weights go to the next tier
    bool resident_exhausted[2];
    std::vector<VkBufferMemory*> cpu_memory_blocks;
    size_t cpu_memory_free;
#if !defined(_WIN32)
    std::vector<void*> host_ptrs;
#endif
};

VkWeightAllocatorPrivate::VkWeightAllocatorPrivate(VkWeightAllocator* _allocator)
    : allocator(_allocator)
{
}

size_t VkWeightAllocatorPrivate::weight_buffer_size_limit(bool host) const
{
    const VulkanDevice* vkdev = allocator->vkdev;

    VkDeviceSize limit = (size_t)-1;
    if (vkdev->info.max_buffer_size())
        limit = std::min(limit, vkdev->info.max_buffer_size());
    if (vkdev->info.max_memory_allocation_size())
        limit = std::min(limit, vkdev->info.max_memory_allocation_size());

    VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    if (host)
        required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
    if (!host && is_unified_weight_memory(vkdev))
        required |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;

    VkDeviceSize heap_size = 0;
    const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
    for (uint32_t i = 0; i < memory_properties.memoryTypeCount; i++)
    {
        const VkMemoryType& type = memory_properties.memoryTypes[i];
        const VkMemoryHeap& heap = memory_properties.memoryHeaps[type.heapIndex];
        if ((type.propertyFlags & required) != required || (host && vkdev->info.type() == 0 && (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)))
            continue;

        heap_size = std::max(heap_size, heap.size);
    }

    limit = std::min(limit, heap_size);
    return round_down((size_t)limit, buffer_offset_alignment);
}

int VkWeightAllocatorPrivate::create_weight_buffer(size_t size, bool host, VkBuffer* buffer, VkMemoryRequirements* memoryRequirements) const
{
    const VulkanDevice* vkdev = allocator->vkdev;

    size_t aligned_size = alignSize(size, buffer_offset_alignment);
    if (aligned_size > weight_buffer_size_limit(host))
        return -1;

    *buffer = allocator->create_buffer(aligned_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    if (!*buffer)
        return -100;

    vkGetBufferMemoryRequirements(vkdev->vkdevice(), *buffer, memoryRequirements);
    return 0;
}

int VkWeightAllocatorPrivate::query_weight_buffer_memory_size(size_t size, bool host, size_t* allocation_size) const
{
    const VulkanDevice* vkdev = allocator->vkdev;

    *allocation_size = 0;
    if (!size)
        return 0;

    VkBuffer buffer = 0;
    VkMemoryRequirements memoryRequirements;
    int ret = create_weight_buffer(size, host, &buffer, &memoryRequirements);
    if (ret != 0)
        return ret;

    *allocation_size = (size_t)memoryRequirements.size;
    vkDestroyBuffer(vkdev->vkdevice(), buffer, 0);
    return 0;
}

// fit buffer capacity to memory requirements, including padding
int VkWeightAllocatorPrivate::fit_weight_buffer_size(size_t memory_limit, bool host, size_t* capacity) const
{
    size_t limit = weight_buffer_size_limit(host);
    if (memory_limit)
        limit = std::min(limit, memory_limit);
    limit = round_down(limit, buffer_offset_alignment);

    if (*capacity > limit)
        *capacity = limit;

    while (*capacity)
    {
        size_t allocation;
        int ret = query_weight_buffer_memory_size(*capacity, host, &allocation);
        if (ret != 0)
            return ret;

        if (allocation <= limit)
            return 0;

        size_t shrink = alignSize(allocation - limit, buffer_offset_alignment);
        if (shrink >= *capacity)
            return -1;

        *capacity -= shrink;
    }

    return -1;
}

int VkWeightAllocatorPrivate::allocate_cpu_memory(size_t size, size_t memory_limit, VkBufferMemory** ptr)
{
    *ptr = 0;

    size_t aligned_size = alignSize(size, buffer_offset_alignment);

    if (aligned_size > cpu_memory_free)
    {
        size_t capacity = std::max(aligned_size, block_size);
        if (memory_limit)
        {
            if (allocated_sizes[1] >= memory_limit)
                return 0;

            size_t available = memory_limit - (size_t)allocated_sizes[1];
            capacity = std::min(capacity, round_down(available, buffer_offset_alignment));
            if (capacity < aligned_size)
                return 0;
        }

        void* cpu_ptr = fastMalloc_with_alignment(capacity, std::max(buffer_offset_alignment, sizeof(void*)));
        if (!cpu_ptr)
        {
            NCNN_LOGE("allocate cpu weight memory failed %lu", (unsigned long)capacity);
            return -100;
        }

        VkBufferMemory* block = new VkBufferMemory;
        block->buffer = 0;
        block->offset = 0;
        block->capacity = capacity;
        block->memory = 0;
        block->mapped_ptr = cpu_ptr;
        block->memory_type_index = (uint32_t)-1;
        block->access_flags = VK_ACCESS_HOST_WRITE_BIT;
        block->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
        block->refcount = 0;
        block->storage_type = 2;

        cpu_memory_blocks.push_back(block);
        cpu_memory_free = capacity;
        allocated_sizes[1] += capacity;
    }

    // return sub buffer
    const VkBufferMemory* block = cpu_memory_blocks.back();
    VkWeightBufferMemory* sub_ptr = new VkWeightBufferMemory;
    sub_ptr->buffer = block->buffer;
    sub_ptr->offset = block->capacity - cpu_memory_free;
    sub_ptr->capacity = aligned_size;
    sub_ptr->memory = block->memory;
    sub_ptr->mapped_ptr = block->mapped_ptr;
    sub_ptr->memory_type_index = block->memory_type_index;
    sub_ptr->access_flags = block->access_flags;
    sub_ptr->stage_flags = block->stage_flags;
    sub_ptr->storage_type = block->storage_type;

    cpu_memory_free -= aligned_size;
    *ptr = sub_ptr;

    return 0;
}

int VkWeightAllocatorPrivate::allocate_resident(size_t size, int storage_type, VkBufferMemory** ptr)
{
    const VulkanDevice* vkdev = allocator->vkdev;

    *ptr = 0;
    size_t aligned_size = alignSize(size, buffer_offset_alignment);
    size_t& free_size = resident_free[storage_type];
    std::vector<VkBufferMemory*>& blocks = resident_blocks[storage_type];

    if (aligned_size > free_size)
    {
        if (resident_exhausted[storage_type])
            return 0;

        bool unified = is_unified_weight_memory(vkdev);
        bool allow_cpu_memory = storage_type == 1 || unified;
        size_t host_limit = unified ? memory_limits[0] - (size_t)allocated_sizes[0] : memory_limits[1];
        if (allow_cpu_memory && !cpu_memory_blocks.empty())
        {
            if (host_limit == 0)
                return 0;

            return allocate_cpu_memory(size, host_limit, ptr);
        }

        uint64_t used = unified ? allocated_sizes[0] + allocated_sizes[1] : allocated_sizes[storage_type];
        if (used >= memory_limits[storage_type])
            return 0;

        size_t available = memory_limits[storage_type] - (size_t)used;
        if (aligned_size > available)
            return 0;

        size_t capacity = std::min(available, std::max(aligned_size, block_size));
        int ret = fit_weight_buffer_size(available, storage_type == 1, &capacity);
        if (ret != 0 || capacity < aligned_size)
        {
            if (allow_cpu_memory)
                return allocate_cpu_memory(size, host_limit, ptr);

            return 0;
        }

        // create buffer
        VkBufferMemory* block = new VkBufferMemory;
        block->buffer = 0;
        block->memory = 0;
        block->mapped_ptr = 0;

        VkMemoryRequirements memoryRequirements;
        ret = create_weight_buffer(capacity, !unified && storage_type == 1, &block->buffer, &memoryRequirements);
        if (ret != 0)
        {
            delete block;

            if (allow_cpu_memory)
                return allocate_cpu_memory(size, host_limit, ptr);

            return -100;
        }

        if (memoryRequirements.size > available)
        {
            vkDestroyBuffer(vkdev->vkdevice(), block->buffer, 0);
            delete block;

            if (allow_cpu_memory)
                return allocate_cpu_memory(size, host_limit, ptr);

            return -100;
        }

        // find memory type
        VkMemoryPropertyFlags required = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        VkMemoryPropertyFlags preferred = 0;
        VkMemoryPropertyFlags avoided = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
        if (unified)
        {
            required |= VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            avoided = 0;
        }
        else if (storage_type == 1)
        {
            required = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT;
            preferred = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
            avoided = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        }

        uint32_t memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, required, preferred, avoided);
        const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
        if (memory_type_index == (uint32_t)-1 || (!unified && storage_type == 1 && (memory_properties.memoryHeaps[memory_properties.memoryTypes[memory_type_index].heapIndex].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)))
        {
            NCNN_LOGE("no suitable weight memory type for storage %d", storage_type);
            vkDestroyBuffer(vkdev->vkdevice(), block->buffer, 0);
            delete block;

            if (allow_cpu_memory)
                return allocate_cpu_memory(size, host_limit, ptr);

            return -100;
        }

        block->offset = 0;
        block->capacity = capacity;
        block->memory_type_index = memory_type_index;
        block->access_flags = 0;
        block->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        block->refcount = 0;
        block->storage_type = storage_type;
        if (unified)
            block->storage_type = 0;

        block->memory = allocator->allocate_memory(memoryRequirements.size, block->memory_type_index);
        if (!block->memory)
        {
            vkDestroyBuffer(vkdev->vkdevice(), block->buffer, 0);
            delete block;

            if (allow_cpu_memory)
                return allocate_cpu_memory(size, host_limit, ptr);

            return -100;
        }

        // ignore memoryRequirements.alignment as we always bind at zero offset
        vkBindBufferMemory(vkdev->vkdevice(), block->buffer, block->memory, 0);

        if (vkdev->is_mappable(block->memory_type_index))
        {
            vkMapMemory(vkdev->vkdevice(), block->memory, 0, VK_WHOLE_SIZE, 0, &block->mapped_ptr);
        }

        allocated_sizes[storage_type] += (size_t)memoryRequirements.size;
        blocks.push_back(block);
        free_size = block->capacity;
    }

    // return sub buffer
    const VkBufferMemory* block = blocks.back();
    VkWeightBufferMemory* sub_ptr = new VkWeightBufferMemory;
    sub_ptr->buffer = block->buffer;
    sub_ptr->offset = block->capacity - free_size;
    sub_ptr->capacity = aligned_size;
    sub_ptr->memory = block->memory;
    sub_ptr->mapped_ptr = block->mapped_ptr;
    sub_ptr->memory_type_index = block->memory_type_index;
    sub_ptr->access_flags = block->access_flags;
    sub_ptr->stage_flags = block->stage_flags;
    sub_ptr->storage_type = block->storage_type;

    free_size -= aligned_size;
    *ptr = sub_ptr;

    return 0;
}

VkWeightAllocator::VkWeightAllocator(const VulkanDevice* _vkdev, bool _prefer_host_memory, size_t preferred_block_size)
    : VkAllocator(_vkdev), d(new VkWeightAllocatorPrivate(this))
{
    d->buffer_offset_alignment = least_common_multiple(vkdev->info.buffer_offset_alignment(), 4);
    d->buffer_offset_alignment = least_common_multiple(d->buffer_offset_alignment, vkdev->info.non_coherent_atom_size());
    d->bind_memory_offset_alignment = vkdev->info.buffer_image_granularity();

    if (vkdev->info.type() == 1)
    {
        // on integrated gpu, there may be device local only memory too, eg. AMD APU
        // assuming larger alignment always keeps us safe :)
        d->buffer_offset_alignment = least_common_multiple(d->buffer_offset_alignment, vkdev->info.memory_map_alignment());
    }

    if (vkdev->info.support_VK_KHR_robustness2() || vkdev->info.support_VK_EXT_robustness2())
    {
        size_t robust_storage_buffer_access_size_alignment = vkdev->info.queryRobustness2Properties().robustStorageBufferAccessSizeAlignment;
        d->buffer_offset_alignment = least_common_multiple(d->buffer_offset_alignment, robust_storage_buffer_access_size_alignment);
    }

    d->host_import_alignment = d->buffer_offset_alignment;
    if (_prefer_host_memory && vkdev->info.support_VK_EXT_external_memory_host())
    {
        size_t min_imported_host_pointer_alignment = vkdev->info.queryExternalMemoryHostProperties().minImportedHostPointerAlignment;
        d->host_import_alignment = least_common_multiple(d->host_import_alignment, min_imported_host_pointer_alignment);
    }

    d->block_size = alignSize(preferred_block_size, d->buffer_offset_alignment);

    d->prefer_host_memory = _prefer_host_memory;
    d->use_weights_in_disk = false;
    d->finalized = false;
    d->memory_limits[0] = d->memory_limits[1] = 0;
    d->allocated_sizes[0] = d->allocated_sizes[1] = 0;
    d->resident_free[0] = d->resident_free[1] = 0;
    d->resident_exhausted[0] = d->resident_exhausted[1] = false;
    d->cpu_memory_free = 0;
}

VkWeightAllocator::~VkWeightAllocator()
{
    clear();

    delete d;
}

VkWeightAllocator::VkWeightAllocator(const VkWeightAllocator&)
    : VkAllocator(0), d(0)
{
}

VkWeightAllocator& VkWeightAllocator::operator=(const VkWeightAllocator&)
{
    return *this;
}

void VkWeightAllocator::clear()
{
    d->file.clear();
    d->file_weights.clear();
    d->finalized = false;

    for (size_t i = 0; i < d->cpu_memory_blocks.size(); i++)
    {
        VkBufferMemory* ptr = d->cpu_memory_blocks[i];

        ncnn::fastFree(ptr->mapped_ptr);

        delete ptr;
    }
    d->cpu_memory_blocks.clear();
    d->cpu_memory_free = 0;

    for (int type = 0; type < 2; type++)
    {
        for (size_t i = 0; i < d->resident_blocks[type].size(); i++)
        {
            VkBufferMemory* ptr = d->resident_blocks[type][i];

            if (ptr->mapped_ptr)
                vkUnmapMemory(vkdev->vkdevice(), ptr->memory);

            vkDestroyBuffer(vkdev->vkdevice(), ptr->buffer, 0);
            vkFreeMemory(vkdev->vkdevice(), ptr->memory, 0);

            delete ptr;
        }
        d->resident_blocks[type].clear();
        d->resident_free[type] = 0;
        d->resident_exhausted[type] = false;
    }

    //     NCNN_LOGE("VkWeightAllocator %lu %lu", d->buffer_blocks.size(), d->dedicated_buffer_blocks.size());

    d->buffer_block_free_spaces.clear();

    for (size_t i = 0; i < d->buffer_blocks.size(); i++)
    {
        VkBufferMemory* ptr = d->buffer_blocks[i];

        if (ptr->mapped_ptr)
            vkUnmapMemory(vkdev->vkdevice(), ptr->memory);

        vkDestroyBuffer(vkdev->vkdevice(), ptr->buffer, 0);
        vkFreeMemory(vkdev->vkdevice(), ptr->memory, 0);

        delete ptr;
    }
    d->buffer_blocks.clear();

    for (size_t i = 0; i < d->dedicated_buffer_blocks.size(); i++)
    {
        VkBufferMemory* ptr = d->dedicated_buffer_blocks[i];

        if (ptr->mapped_ptr)
            vkUnmapMemory(vkdev->vkdevice(), ptr->memory);

        vkDestroyBuffer(vkdev->vkdevice(), ptr->buffer, 0);
        vkFreeMemory(vkdev->vkdevice(), ptr->memory, 0);

        delete ptr;
    }
    d->dedicated_buffer_blocks.clear();

    d->image_memory_block_free_spaces.clear();

    for (size_t i = 0; i < d->image_memory_blocks.size(); i++)
    {
        VkDeviceMemory memory = d->image_memory_blocks[i];

        vkFreeMemory(vkdev->vkdevice(), memory, 0);
    }
    d->image_memory_blocks.clear();

    for (size_t i = 0; i < d->dedicated_image_memory_blocks.size(); i++)
    {
        VkDeviceMemory memory = d->dedicated_image_memory_blocks[i];

        vkFreeMemory(vkdev->vkdevice(), memory, 0);
    }
    d->dedicated_image_memory_blocks.clear();

#if !defined(_WIN32)
    for (size_t i = 0; i < d->host_ptrs.size(); i++)
    {
        void* host_ptr = d->host_ptrs[i];

        ncnn::fastFree(host_ptr);
    }
    d->host_ptrs.clear();
#endif
    d->allocated_sizes[0] = 0;
    d->allocated_sizes[1] = 0;
}

void VkWeightAllocator::set_weight_file_directory(const char* path)
{
    d->file.set_directory(path);
}

void VkWeightAllocator::set_weights_in_disk(bool enable)
{
    d->use_weights_in_disk = enable;
}

void VkWeightAllocator::set_weight_memory_limit(size_t device_memory_limit, size_t host_memory_limit)
{
    if (is_unified_weight_memory(vkdev))
    {
        // one resident tier, the smaller positive limit applies
        device_memory_limit = device_memory_limit && host_memory_limit ? std::min(device_memory_limit, host_memory_limit) : std::max(device_memory_limit, host_memory_limit);
        host_memory_limit = 0;
    }
    d->memory_limits[0] = device_memory_limit;
    d->memory_limits[1] = host_memory_limit;
}

void VkWeightAllocator::get_weight_memory_usage(uint64_t& device_bytes, uint64_t& host_bytes) const
{
    device_bytes = d->allocated_sizes[0];
    host_bytes = d->allocated_sizes[1];
}

int VkWeightAllocator::finalize_weights()
{
    if (d->finalized)
        return 0;

    int ret = d->file.finalize();
    if (ret != 0)
        return ret;

    for (size_t i = 0; i < d->file_weights.size(); i++)
    {
        VkBufferMemory* ptr = d->file_weights[i];
        if (!ptr)
            continue;

        ptr->access_flags = VK_ACCESS_HOST_READ_BIT;
        ptr->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    }

    d->finalized = true;
    return 0;
}

VkBufferMemory* VkWeightAllocator::fastMalloc(size_t size)
{
    if (d->use_weights_in_disk && (d->memory_limits[0] || d->memory_limits[1]))
    {
        // fill device, host and disk in loading order
        for (int type = 0; type < 2; type++)
        {
            if (!d->memory_limits[type])
                continue;

            VkBufferMemory* ptr = 0;
            int ret = d->allocate_resident(size, type, &ptr);
            if (ret != 0)
            {
                NCNN_LOGE("weight allocator fallback from %s memory", type == 0 ? "device" : "host");
                d->resident_exhausted[type] = true;
                continue;
            }
            if (ptr)
                return ptr;
        }
    }
    if (d->use_weights_in_disk)
    {
        int ret = d->file.open();
        if (ret != 0)
        {
            if (d->file.has_directory() || d->memory_limits[0] || d->memory_limits[1])
                return 0;

            NCNN_LOGE("disk weights unavailable, using resident weights");
            d->use_weights_in_disk = false;
        }
    }
    if (d->use_weights_in_disk)
    {
        // the file is sealed by finalize_weights()
        if (d->finalized)
            return 0;

        size_t aligned_size = alignSize(size, d->buffer_offset_alignment);
        void* mapped_ptr = 0;
        int ret = d->file.reserve(aligned_size, d->buffer_offset_alignment, mapped_ptr);
        if (ret != 0)
        {
            NCNN_LOGE("reserve weight file failed");
            return 0;
        }
        memset((unsigned char*)mapped_ptr + size, 0, aligned_size - size);

        VkWeightBufferMemory* ptr = new VkWeightBufferMemory;
        ptr->buffer = 0;
        ptr->offset = 0;
        ptr->capacity = aligned_size;
        ptr->memory = 0;
        ptr->mapped_ptr = mapped_ptr;
        ptr->memory_type_index = (uint32_t)-1;
        ptr->access_flags = VK_ACCESS_HOST_WRITE_BIT;
        ptr->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
        ptr->storage_type = 3;
        ptr->file_index = d->file_weights.size();

        d->file_weights.push_back(ptr);
        return ptr;
    }

    //     NCNN_LOGE("VkWeightAllocator fastMalloc %lu", size);

    size_t aligned_size = alignSize(size, d->buffer_offset_alignment);

    const int buffer_block_count = d->buffer_blocks.size();

    // find first spare space in buffer_blocks
    for (int i = 0; i < buffer_block_count; i++)
    {
        size_t free_size = d->buffer_block_free_spaces[i];
        if (free_size >= aligned_size)
        {
            size_t block_offset = d->block_size - free_size;

            // return sub buffer
            VkBufferMemory* ptr = new VkWeightBufferMemory;

            ptr->buffer = d->buffer_blocks[i]->buffer;
            ptr->offset = block_offset;
            ptr->memory = d->buffer_blocks[i]->memory;
            ptr->capacity = aligned_size;
            ptr->mapped_ptr = d->buffer_blocks[i]->mapped_ptr;
            ptr->memory_type_index = d->buffer_blocks[i]->memory_type_index;
            ptr->storage_type = 0;
            if (!vkdev->is_device_local(ptr->memory_type_index))
                ptr->storage_type = 1;
            ptr->access_flags = 0;
            ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

            d->buffer_block_free_spaces[i] -= aligned_size;

            return ptr;
        }
    }

    if (!d->cpu_memory_blocks.empty())
    {
        VkBufferMemory* ptr = 0;
        d->allocate_cpu_memory(size, 0, &ptr);
        return ptr;
    }

    size_t new_block_size = std::max(d->block_size, aligned_size);

    // create new block
    VkBufferMemory* block = new VkBufferMemory;
    block->memory = 0;

#if !defined(_WIN32)
    if (d->prefer_host_memory && vkdev->info.support_VK_EXT_external_memory_host())
    {
        block->buffer = create_import_host_buffer(new_block_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }
    else
#endif
    {
        block->buffer = create_buffer(new_block_size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    }
    if (!block->buffer)
    {
        delete block;

        if (!d->prefer_host_memory)
            return 0;

        VkBufferMemory* ptr = 0;
        d->allocate_cpu_memory(size, 0, &ptr);
        return ptr;
    }
    block->offset = 0;

    if (vkdev->info.support_VK_KHR_get_memory_requirements2() && vkdev->info.support_VK_KHR_dedicated_allocation() && !d->prefer_host_memory)
    {
        VkBufferMemoryRequirementsInfo2KHR bufferMemoryRequirementsInfo2;
        bufferMemoryRequirementsInfo2.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2_KHR;
        bufferMemoryRequirementsInfo2.pNext = 0;
        bufferMemoryRequirementsInfo2.buffer = block->buffer;

        VkMemoryRequirements2KHR memoryRequirements2;
        memoryRequirements2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2_KHR;
        memoryRequirements2.pNext = 0;

        VkMemoryDedicatedRequirementsKHR memoryDedicatedRequirements;
        memoryDedicatedRequirements.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS_KHR;
        memoryDedicatedRequirements.pNext = 0;
        memoryRequirements2.pNext = &memoryDedicatedRequirements;

        vkdev->vkGetBufferMemoryRequirements2KHR(vkdev->vkdevice(), &bufferMemoryRequirementsInfo2, &memoryRequirements2);

        bool dedicatedAllocation = memoryDedicatedRequirements.requiresDedicatedAllocation || memoryDedicatedRequirements.prefersDedicatedAllocation;

        if (dedicatedAllocation)
        {
            // setup memory type and alignment
            if (buffer_memory_type_index == (uint32_t)-1)
            {
                if (vkdev->info.type() == 1)
                {
                    // integrated gpu, prefer unified memory
                    buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

                    // on amd integrated gpu, there is a faster and larger device-only heap
                    uint32_t device_local_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                    const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
                    uint32_t buffer_heap_index = memory_properties.memoryTypes[buffer_memory_type_index].heapIndex;
                    uint32_t device_local_heap_index = memory_properties.memoryTypes[device_local_memory_type_index].heapIndex;
                    if (device_local_heap_index < buffer_heap_index && memory_properties.memoryHeaps[device_local_heap_index].size > memory_properties.memoryHeaps[buffer_heap_index].size)
                    {
                        buffer_memory_type_index = device_local_memory_type_index;
                    }
                }
                else
                {
                    // discrete gpu, device local
                    if (vkdev->info.type() != 0 && vkdev->info.resizable_bar_enabled())
                    {
                        buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                    }
                    else
                    {
                        buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                    }
                }

                mappable = vkdev->is_mappable(buffer_memory_type_index);
                coherent = vkdev->is_coherent(buffer_memory_type_index);
                cached = vkdev->is_cached(buffer_memory_type_index);
            }

            block->memory = allocate_dedicated_memory(memoryRequirements2.memoryRequirements.size, buffer_memory_type_index, 0, block->buffer);
            if (!block->memory)
            {
                vkDestroyBuffer(vkdev->vkdevice(), block->buffer, 0);
                delete block;
                return 0;
            }

            // ignore memoryRequirements2.memoryRequirements.alignment as we always bind at zero offset
            vkBindBufferMemory(vkdev->vkdevice(), block->buffer, block->memory, 0);

            block->mapped_ptr = 0;
            if (mappable)
            {
                vkMapMemory(vkdev->vkdevice(), block->memory, 0, new_block_size, 0, &block->mapped_ptr);
            }

            block->memory_type_index = buffer_memory_type_index;

            block->storage_type = 0;
            if (!vkdev->is_device_local(block->memory_type_index))
                block->storage_type = 1;

            d->dedicated_buffer_blocks.push_back(block);
            d->allocated_sizes[block->storage_type] += memoryRequirements2.memoryRequirements.size;

            // return sub buffer
            VkBufferMemory* ptr = new VkWeightBufferMemory;

            ptr->buffer = block->buffer;
            ptr->offset = 0;
            ptr->memory = block->memory;
            ptr->capacity = new_block_size;
            ptr->mapped_ptr = block->mapped_ptr;
            ptr->memory_type_index = block->memory_type_index;
            ptr->storage_type = 0;
            if (!vkdev->is_device_local(ptr->memory_type_index))
                ptr->storage_type = 1;
            ptr->access_flags = 0;
            ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

            return ptr;
        }
    }

    VkMemoryRequirements memoryRequirements;
    vkGetBufferMemoryRequirements(vkdev->vkdevice(), block->buffer, &memoryRequirements);

    size_t allocation_size = memoryRequirements.size;

    if (d->prefer_host_memory)
    {
#if !defined(_WIN32)
        if (vkdev->info.support_VK_EXT_external_memory_host())
        {
            size_t import_size = alignSize(memoryRequirements.size, d->host_import_alignment);
            void* host_ptr = fastMalloc_with_alignment(import_size, d->host_import_alignment);

            if (host_ptr)
            {
                VkMemoryHostPointerPropertiesEXT pointerProperties;
                pointerProperties.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
                pointerProperties.pNext = 0;
                VkResult ret = vkdev->vkGetMemoryHostPointerPropertiesEXT(vkdev->vkdevice(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &pointerProperties);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkGetMemoryHostPointerPropertiesEXT failed %d", ret);
                    ncnn::fastFree(host_ptr);
                    vkDestroyBuffer(vkdev->vkdevice(), block->buffer, 0);
                    delete block;

                    VkBufferMemory* ptr = 0;
                    d->allocate_cpu_memory(size, 0, &ptr);
                    return ptr;
                }

                // setup memory type and alignment
                if (buffer_memory_type_index == (uint32_t)-1)
                {
                    buffer_memory_type_index = vkdev->find_memory_index(pointerProperties.memoryTypeBits & memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
                }
                if (buffer_memory_type_index != (uint32_t)-1 && (vkdev->info.type() != 0 || !vkdev->is_device_local(buffer_memory_type_index)))
                {
                    mappable = vkdev->is_mappable(buffer_memory_type_index);
                    coherent = vkdev->is_coherent(buffer_memory_type_index);
                    cached = vkdev->is_cached(buffer_memory_type_index);
                    block->memory = allocate_import_host_memory(import_size, buffer_memory_type_index, host_ptr);
                }

                if (!block->memory)
                {
                    ncnn::fastFree(host_ptr);
                }
                else
                {
                    allocation_size = import_size;
                    d->host_ptrs.push_back(host_ptr);
                }
            }
        }
        else
#endif // !defined(_WIN32)
        {
            // setup memory type and alignment
            if (buffer_memory_type_index == (uint32_t)-1)
            {
                buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            }
            if (buffer_memory_type_index != (uint32_t)-1 && (vkdev->info.type() != 0 || !vkdev->is_device_local(buffer_memory_type_index)))
            {
                mappable = vkdev->is_mappable(buffer_memory_type_index);
                coherent = vkdev->is_coherent(buffer_memory_type_index);
                cached = vkdev->is_cached(buffer_memory_type_index);
                block->memory = allocate_memory(memoryRequirements.size, buffer_memory_type_index);
            }
        }
    }
    if (!d->prefer_host_memory)
    {
        // setup memory type and alignment
        if (buffer_memory_type_index == (uint32_t)-1)
        {
            if (vkdev->info.type() == 1)
            {
                // integrated gpu, prefer unified memory
                buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

                // on amd integrated gpu, there is a faster and larger device-only heap
                uint32_t device_local_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
                uint32_t buffer_heap_index = memory_properties.memoryTypes[buffer_memory_type_index].heapIndex;
                uint32_t device_local_heap_index = memory_properties.memoryTypes[device_local_memory_type_index].heapIndex;
                if (device_local_heap_index < buffer_heap_index && memory_properties.memoryHeaps[device_local_heap_index].size > memory_properties.memoryHeaps[buffer_heap_index].size)
                {
                    buffer_memory_type_index = device_local_memory_type_index;
                }
            }
            else
            {
                // discrete gpu, device local
                if (vkdev->info.type() != 0 && vkdev->info.resizable_bar_enabled())
                {
                    buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                }
                else
                {
                    buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                }
            }

            mappable = vkdev->is_mappable(buffer_memory_type_index);
            coherent = vkdev->is_coherent(buffer_memory_type_index);
            cached = vkdev->is_cached(buffer_memory_type_index);
        }

        block->memory = allocate_memory(memoryRequirements.size, buffer_memory_type_index);
    }
    if (!block->memory)
    {
        vkDestroyBuffer(vkdev->vkdevice(), block->buffer, 0);
        delete block;

        if (!d->prefer_host_memory)
            return 0;

        VkBufferMemory* ptr = 0;
        d->allocate_cpu_memory(size, 0, &ptr);
        return ptr;
    }

    // ignore memoryRequirements.alignment as we always bind at zero offset
    vkBindBufferMemory(vkdev->vkdevice(), block->buffer, block->memory, 0);

    //     NCNN_LOGE("VkWeightAllocator M %p", block->buffer);

    block->mapped_ptr = 0;
    if (mappable)
    {
        vkMapMemory(vkdev->vkdevice(), block->memory, 0, new_block_size, 0, &block->mapped_ptr);
    }

    block->memory_type_index = buffer_memory_type_index;
    block->storage_type = 0;
    if (!vkdev->is_device_local(block->memory_type_index))
        block->storage_type = 1;

    d->buffer_blocks.push_back(block);
    d->allocated_sizes[block->storage_type] += allocation_size;

    d->buffer_block_free_spaces.push_back(new_block_size - aligned_size);

    // return sub buffer
    VkBufferMemory* ptr = new VkWeightBufferMemory;

    ptr->buffer = block->buffer;
    ptr->offset = 0;
    ptr->memory = block->memory;
    ptr->capacity = aligned_size;
    ptr->mapped_ptr = block->mapped_ptr;
    ptr->memory_type_index = block->memory_type_index;
    ptr->storage_type = 0;
    if (!vkdev->is_device_local(ptr->memory_type_index))
        ptr->storage_type = 1;
    ptr->access_flags = 0;
    ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

    return ptr;
}

void VkWeightAllocator::fastFree(VkBufferMemory* ptr)
{
    VkWeightBufferMemory* wptr = static_cast<VkWeightBufferMemory*>(ptr);
    if (wptr->file_index != (size_t)-1)
        d->file_weights[wptr->file_index] = 0;

    delete wptr;
}

int VkWeightAllocator::flush(VkBufferMemory* ptr)
{
    // cpu memory needs no flush, file mappings are flushed by finalize_weights()
    if (ptr->storage_type == 2 || ptr->storage_type == 3)
        return 0;

    if (vkdev->is_coherent(ptr->memory_type_index))
        return 0;

    VkMappedMemoryRange mappedMemoryRange;
    mappedMemoryRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mappedMemoryRange.pNext = 0;
    mappedMemoryRange.memory = ptr->memory;
    mappedMemoryRange.offset = round_down(ptr->offset, vkdev->info.non_coherent_atom_size());
    mappedMemoryRange.size = round_up(ptr->offset + ptr->capacity, vkdev->info.non_coherent_atom_size()) - mappedMemoryRange.offset;

    VkResult ret = vkFlushMappedMemoryRanges(vkdev->vkdevice(), 1, &mappedMemoryRange);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkFlushMappedMemoryRanges failed %d", ret);
        return -1;
    }

    return 0;
}

int VkWeightAllocator::invalidate(VkBufferMemory* ptr)
{
    // cpu memory and file mappings need no invalidate
    if (ptr->storage_type == 2 || ptr->storage_type == 3)
        return 0;

    if (vkdev->is_coherent(ptr->memory_type_index))
        return 0;

    VkMappedMemoryRange mappedMemoryRange;
    mappedMemoryRange.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
    mappedMemoryRange.pNext = 0;
    mappedMemoryRange.memory = ptr->memory;
    mappedMemoryRange.offset = round_down(ptr->offset, vkdev->info.non_coherent_atom_size());
    mappedMemoryRange.size = round_up(ptr->offset + ptr->capacity, vkdev->info.non_coherent_atom_size()) - mappedMemoryRange.offset;

    VkResult ret = vkInvalidateMappedMemoryRanges(vkdev->vkdevice(), 1, &mappedMemoryRange);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkInvalidateMappedMemoryRanges failed %d", ret);
        return -1;
    }

    return 0;
}

VkImageMemory* VkWeightAllocator::fastMalloc(int w, int h, int c, size_t elemsize, int elempack)
{
    if (d->memory_limits[0] || d->memory_limits[1])
    {
        NCNN_LOGE("image weights are not supported with a disk weight memory limit");
        return 0;
    }
    if (elempack != 1 && elempack != 4 && elempack != 8 && elempack != 16 && elempack != 32 && elempack != 64)
    {
        NCNN_LOGE("elempack must be 1 4 8 16 32 64");
        return 0;
    }

    // resolve format
    VkFormat format = VK_FORMAT_UNDEFINED;

    if (elemsize / elempack == 4)
    {
        // fp32
        if (elempack == 1) format = VK_FORMAT_R32_SFLOAT;
        if (elempack == 4) format = VK_FORMAT_R32G32B32A32_SFLOAT;
        if (elempack == 8) format = VK_FORMAT_R32G32B32A32_SFLOAT;
        if (elempack == 16) format = VK_FORMAT_R32G32B32A32_SFLOAT;
        if (elempack == 32) format = VK_FORMAT_R32G32B32A32_SFLOAT;
        if (elempack == 64) format = VK_FORMAT_R32G32B32A32_SFLOAT;
    }
    if (elemsize / elempack == 2)
    {
        // fp16
        if (elempack == 1) format = VK_FORMAT_R16_SFLOAT;
        if (elempack == 4) format = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (elempack == 8) format = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (elempack == 16) format = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (elempack == 32) format = VK_FORMAT_R16G16B16A16_SFLOAT;
        if (elempack == 64) format = VK_FORMAT_R16G16B16A16_SFLOAT;
    }
    if (elemsize / elempack == 1)
    {
        // int8
        if (elempack == 1) format = VK_FORMAT_R8_SINT;
        if (elempack == 4) format = VK_FORMAT_R8G8B8A8_SINT;
        if (elempack == 8) format = VK_FORMAT_R8G8B8A8_SINT;
        if (elempack == 16) format = VK_FORMAT_R8G8B8A8_SINT;
        if (elempack == 32) format = VK_FORMAT_R8G8B8A8_SINT;
        if (elempack == 64) format = VK_FORMAT_R8G8B8A8_SINT;
    }

    // resolve image width height depth
    int width = w;
    int height = h;
    int depth = c;

    // large elempack spills on image w
    if (elempack == 8) width *= 2;
    if (elempack == 16) width *= 4;
    if (elempack == 32) width *= 8;
    if (elempack == 64) width *= 16;

    if (width > (int)vkdev->info.max_image_dimension_3d() || height > (int)vkdev->info.max_image_dimension_3d() || depth > (int)vkdev->info.max_image_dimension_3d())
    {
        NCNN_LOGE("image dimension too large %d %d %d > %d", width, height, depth, (int)vkdev->info.max_image_dimension_3d());
        return 0;
    }

    VkImageMemory* ptr = new VkImageMemory;

    ptr->image = create_image(width, height, depth, format, VK_IMAGE_TILING_OPTIMAL, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    ptr->width = width;
    ptr->height = height;
    ptr->depth = depth;
    ptr->format = format;

    if (vkdev->info.support_VK_KHR_get_memory_requirements2() && vkdev->info.support_VK_KHR_dedicated_allocation() && !d->prefer_host_memory)
    {
        VkImageMemoryRequirementsInfo2KHR imageMemoryRequirementsInfo2;
        imageMemoryRequirementsInfo2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2_KHR;
        imageMemoryRequirementsInfo2.pNext = 0;
        imageMemoryRequirementsInfo2.image = ptr->image;

        VkMemoryRequirements2KHR memoryRequirements2;
        memoryRequirements2.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2_KHR;
        memoryRequirements2.pNext = 0;

        VkMemoryDedicatedRequirementsKHR memoryDedicatedRequirements;
        memoryDedicatedRequirements.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS_KHR;
        memoryDedicatedRequirements.pNext = 0;
        memoryRequirements2.pNext = &memoryDedicatedRequirements;

        vkdev->vkGetImageMemoryRequirements2KHR(vkdev->vkdevice(), &imageMemoryRequirementsInfo2, &memoryRequirements2);

        bool dedicatedAllocation = memoryDedicatedRequirements.requiresDedicatedAllocation || memoryDedicatedRequirements.prefersDedicatedAllocation;

        if (dedicatedAllocation)
        {
            // setup memory type and alignment
            if (image_memory_type_index == (uint32_t)-1)
            {
                if (vkdev->info.type() == 1)
                {
                    // integrated gpu, prefer unified memory
                    image_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

                    // on amd integrated gpu, there is a faster and larger device-only heap
                    uint32_t device_local_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                    const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
                    uint32_t buffer_heap_index = memory_properties.memoryTypes[image_memory_type_index].heapIndex;
                    uint32_t device_local_heap_index = memory_properties.memoryTypes[device_local_memory_type_index].heapIndex;
                    if (device_local_heap_index < buffer_heap_index && memory_properties.memoryHeaps[device_local_heap_index].size > memory_properties.memoryHeaps[buffer_heap_index].size)
                    {
                        image_memory_type_index = device_local_memory_type_index;
                    }
                }
                else
                {
                    // discrete gpu, device local
                    if (vkdev->info.type() != 0 && vkdev->info.resizable_bar_enabled())
                    {
                        image_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                    }
                    else
                    {
                        image_memory_type_index = vkdev->find_memory_index(memoryRequirements2.memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                    }
                }

                mappable = vkdev->is_mappable(image_memory_type_index);
                coherent = vkdev->is_coherent(image_memory_type_index);
                cached = vkdev->is_cached(image_memory_type_index);
            }

            // bind memory
            ptr->memory = allocate_dedicated_memory(memoryRequirements2.memoryRequirements.size, image_memory_type_index, ptr->image, 0);
            if (!ptr->memory)
            {
                vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);
                delete ptr;
                return 0;
            }
            ptr->bind_offset = 0;
            ptr->bind_capacity = memoryRequirements2.memoryRequirements.size;

            // ignore memoryRequirements2.memoryRequirements.alignment as we always bind at zero offset
            vkBindImageMemory(vkdev->vkdevice(), ptr->image, ptr->memory, ptr->bind_offset);

            // do not allow host access to optimal tiling image
            ptr->mapped_ptr = 0;
            ptr->memory_type_index = image_memory_type_index;

            ptr->imageview = create_imageview(ptr->image, format);

            ptr->access_flags = 0;
            ptr->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            ptr->command_refcount = 0;

            d->dedicated_image_memory_blocks.push_back(ptr->memory);
            d->allocated_sizes[vkdev->is_device_local(ptr->memory_type_index) ? 0 : 1] += memoryRequirements2.memoryRequirements.size;

            return ptr;
        }
    }

    VkMemoryRequirements memoryRequirements;
    vkGetImageMemoryRequirements(vkdev->vkdevice(), ptr->image, &memoryRequirements);

    const size_t size = memoryRequirements.size;
    const size_t alignment = std::max((size_t)memoryRequirements.alignment, d->bind_memory_offset_alignment);

    size_t aligned_size = alignSize(size, alignment);

    const int image_memory_block_count = d->image_memory_blocks.size();

    // find first spare space in buffer_blocks
    for (int i = 0; i < image_memory_block_count; i++)
    {
        // we cannot use image_memory_block_free_spaces[i] directly for base offset alignment
        size_t bind_base_offset = d->block_size - d->image_memory_block_free_spaces[i];
        size_t bind_offset = alignSize(bind_base_offset, alignment);
        if (d->image_memory_block_free_spaces[i] >= aligned_size + (bind_offset - bind_base_offset))
        {
            // bind at memory offset
            ptr->memory = d->image_memory_blocks[i];
            ptr->bind_offset = bind_offset;
            ptr->bind_capacity = aligned_size;

            vkBindImageMemory(vkdev->vkdevice(), ptr->image, ptr->memory, ptr->bind_offset);

            // do not allow host access to optimal tiling image
            ptr->mapped_ptr = 0;
            ptr->memory_type_index = image_memory_type_index;

            ptr->imageview = create_imageview(ptr->image, format);

            ptr->access_flags = 0;
            ptr->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
            ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            ptr->command_refcount = 0;

            if (bind_base_offset != bind_offset)
            {
                // NOTE there is small offset inside bind_base_offset and bind_offset
                // adjust ptr->bind_offset and ptr->bind_capacity after vkBindImageMemory
                // so that memory management could be easier
                aligned_size += (bind_offset - bind_base_offset);

                ptr->bind_offset = bind_base_offset;
                ptr->bind_capacity = aligned_size;
            }

            d->image_memory_block_free_spaces[i] -= aligned_size;

            return ptr;
        }
    }

    // create new block
    size_t new_block_size = std::max(d->block_size, aligned_size);
    size_t allocation_size = new_block_size;

    if (d->prefer_host_memory)
    {
#if !defined(_WIN32)
        if (vkdev->info.support_VK_EXT_external_memory_host())
        {
            size_t import_size = alignSize(new_block_size, d->host_import_alignment);
            void* host_ptr = fastMalloc_with_alignment(import_size, d->host_import_alignment);

            if (host_ptr)
            {
                VkMemoryHostPointerPropertiesEXT pointerProperties;
                pointerProperties.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
                pointerProperties.pNext = 0;
                VkResult ret = vkdev->vkGetMemoryHostPointerPropertiesEXT(vkdev->vkdevice(), VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, host_ptr, &pointerProperties);
                if (ret != VK_SUCCESS)
                {
                    NCNN_LOGE("vkGetMemoryHostPointerPropertiesEXT failed %d", ret);
                    ncnn::fastFree(host_ptr);
                    vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);
                    delete ptr;
                    return 0;
                }

                // setup memory type and alignment
                if (image_memory_type_index == (uint32_t)-1)
                {
                    image_memory_type_index = vkdev->find_memory_index(pointerProperties.memoryTypeBits, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

                    mappable = vkdev->is_mappable(image_memory_type_index);
                    coherent = vkdev->is_coherent(image_memory_type_index);
                    cached = vkdev->is_cached(image_memory_type_index);
                }

                ptr->memory = allocate_import_host_memory(import_size, image_memory_type_index, host_ptr);
                if (!ptr->memory)
                {
                    // oom
                    ncnn::fastFree(host_ptr);
                    d->prefer_host_memory = false;
                }
                else
                {
                    allocation_size = import_size;
                    d->host_ptrs.push_back(host_ptr);
                }
            }
            else
            {
                // oom
                d->prefer_host_memory = false;
            }
        }
        else
#endif // !defined(_WIN32)
        {
            // setup memory type and alignment
            if (image_memory_type_index == (uint32_t)-1)
            {
                image_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

                mappable = vkdev->is_mappable(image_memory_type_index);
                coherent = vkdev->is_coherent(image_memory_type_index);
                cached = vkdev->is_cached(image_memory_type_index);
            }

            // bind at memory offset
            ptr->memory = allocate_memory(new_block_size, image_memory_type_index);
            if (!ptr->memory)
            {
                // oom
                d->prefer_host_memory = false;
            }
        }

        if (!d->prefer_host_memory)
        {
            NCNN_LOGE("weight allocator fallback to device memory");
            buffer_memory_type_index = (uint32_t)-1;
            image_memory_type_index = (uint32_t)-1;
        }
    }
    if (!d->prefer_host_memory)
    {
        // setup memory type and alignment
        if (image_memory_type_index == (uint32_t)-1)
        {
            if (vkdev->info.type() == 1)
            {
                // integrated gpu, prefer unified memory
                image_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0);

                // on amd integrated gpu, there is a faster and larger device-only heap
                uint32_t device_local_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                const VkPhysicalDeviceMemoryProperties& memory_properties = vkdev->info.physicalDeviceMemoryProperties();
                uint32_t buffer_heap_index = memory_properties.memoryTypes[image_memory_type_index].heapIndex;
                uint32_t device_local_heap_index = memory_properties.memoryTypes[device_local_memory_type_index].heapIndex;
                if (device_local_heap_index < buffer_heap_index && memory_properties.memoryHeaps[device_local_heap_index].size > memory_properties.memoryHeaps[buffer_heap_index].size)
                {
                    image_memory_type_index = device_local_memory_type_index;
                }
            }
            else
            {
                // discrete gpu, device local
                if (vkdev->info.type() != 0 && vkdev->info.resizable_bar_enabled())
                {
                    image_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
                }
                else
                {
                    image_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
                }
            }

            mappable = vkdev->is_mappable(image_memory_type_index);
            coherent = vkdev->is_coherent(image_memory_type_index);
            cached = vkdev->is_cached(image_memory_type_index);
        }

        // bind at memory offset
        ptr->memory = allocate_memory(new_block_size, image_memory_type_index);
    }
    if (!ptr->memory)
    {
        vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);
        delete ptr;
        return 0;
    }
    ptr->bind_offset = 0;
    ptr->bind_capacity = aligned_size;

    // ignore memoryRequirements2.memoryRequirements.alignment as we always bind at zero offset
    vkBindImageMemory(vkdev->vkdevice(), ptr->image, ptr->memory, ptr->bind_offset);

    // do not allow host access to optimal tiling image
    ptr->mapped_ptr = 0;
    ptr->memory_type_index = image_memory_type_index;

    ptr->imageview = create_imageview(ptr->image, format);

    ptr->access_flags = 0;
    ptr->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    ptr->command_refcount = 0;

    d->image_memory_blocks.push_back(ptr->memory);
    d->allocated_sizes[vkdev->is_device_local(ptr->memory_type_index) ? 0 : 1] += allocation_size;
    d->image_memory_block_free_spaces.push_back(new_block_size - aligned_size);

    return ptr;
}

void VkWeightAllocator::fastFree(VkImageMemory* ptr)
{
    //     NCNN_LOGE("VkWeightAllocator F %p", ptr->memory);

    if (!ptr->command_refcount)
    {
        vkDestroyImageView(vkdev->vkdevice(), ptr->imageview, 0);
        vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);

        delete ptr;
    }
}

class VkStagingAllocatorPrivate
{
public:
    unsigned int size_compare_ratio; // 0~256
    size_t idle_bytes;
    std::list<VkBufferMemory*> buffer_budgets;
};

VkStagingAllocator::VkStagingAllocator(const VulkanDevice* _vkdev)
    : VkAllocator(_vkdev), d(new VkStagingAllocatorPrivate)
{
    mappable = true;
    coherent = true;

    d->size_compare_ratio = 192; // 0.75f * 256
    d->idle_bytes = 0;
}

VkStagingAllocator::~VkStagingAllocator()
{
    clear();

    delete d;
}

VkStagingAllocator::VkStagingAllocator(const VkStagingAllocator&)
    : VkAllocator(0), d(0)
{
}

VkStagingAllocator& VkStagingAllocator::operator=(const VkStagingAllocator&)
{
    return *this;
}

void VkStagingAllocator::set_size_compare_ratio(float scr)
{
    if (scr < 0.f || scr > 1.f)
    {
        NCNN_LOGE("invalid size compare ratio %f", scr);
        return;
    }

    d->size_compare_ratio = (unsigned int)(scr * 256);
}

void VkStagingAllocator::clear()
{
    //     NCNN_LOGE("VkStagingAllocator %lu", buffer_budgets.size());

    for (std::list<VkBufferMemory*>::iterator it = d->buffer_budgets.begin(); it != d->buffer_budgets.end(); it++)
    {
        VkBufferMemory* ptr = *it;

        //         NCNN_LOGE("VkStagingAllocator F %p", ptr->buffer);

        vkUnmapMemory(vkdev->vkdevice(), ptr->memory);
        vkDestroyBuffer(vkdev->vkdevice(), ptr->buffer, 0);
        vkFreeMemory(vkdev->vkdevice(), ptr->memory, 0);

        delete ptr;
    }
    d->buffer_budgets.clear();
    d->idle_bytes = 0;
}

VkBufferMemory* VkStagingAllocator::fastMalloc(size_t size)
{
    // find free budget
    std::list<VkBufferMemory*>::iterator it = d->buffer_budgets.begin();
    for (; it != d->buffer_budgets.end(); it++)
    {
        VkBufferMemory* ptr = *it;

        size_t capacity = ptr->capacity;

        // size_compare_ratio ~ 100%
        if (capacity >= size && ((capacity * d->size_compare_ratio) >> 8) <= size)
        {
            d->buffer_budgets.erase(it);
            d->idle_bytes -= capacity;

            //             NCNN_LOGE("VkStagingAllocator M %p %lu reused %lu", ptr->buffer, size, capacity);

            return ptr;
        }
    }

    VkBufferMemory* ptr = new VkBufferMemory;

    ptr->buffer = create_buffer(size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    ptr->offset = 0;

    VkMemoryRequirements memoryRequirements;
    vkGetBufferMemoryRequirements(vkdev->vkdevice(), ptr->buffer, &memoryRequirements);

    // setup memory type
    if (buffer_memory_type_index == (uint32_t)-1)
    {
        buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (buffer_memory_type_index != (uint32_t)-1)
        {
            coherent = vkdev->is_coherent(buffer_memory_type_index);
            cached = vkdev->is_cached(buffer_memory_type_index);
        }
    }

    ptr->memory = allocate_memory(memoryRequirements.size, buffer_memory_type_index);
    if (!ptr->memory)
    {
        vkDestroyBuffer(vkdev->vkdevice(), ptr->buffer, 0);
        delete ptr;
        return 0;
    }

    // ignore memoryRequirements.alignment as we always bind at zero offset
    vkBindBufferMemory(vkdev->vkdevice(), ptr->buffer, ptr->memory, 0);

    ptr->capacity = size;

    vkMapMemory(vkdev->vkdevice(), ptr->memory, 0, size, 0, &ptr->mapped_ptr);

    ptr->memory_type_index = buffer_memory_type_index;

    ptr->access_flags = 0;
    ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    ptr->storage_type = 0;

    //     NCNN_LOGE("VkStagingAllocator M %p %lu", ptr->buffer, size);

    return ptr;
}

void VkStagingAllocator::fastFree(VkBufferMemory* ptr)
{
    //     NCNN_LOGE("VkStagingAllocator F %p", ptr->buffer);

    // bound idle cache retention on shared device staging allocators
    const size_t max_idle_count = 64;
    const size_t max_idle_bytes = 256 * 1024 * 1024;
    if (d->buffer_budgets.size() >= max_idle_count || d->idle_bytes + ptr->capacity > max_idle_bytes)
    {
        vkUnmapMemory(vkdev->vkdevice(), ptr->memory);
        vkDestroyBuffer(vkdev->vkdevice(), ptr->buffer, 0);
        vkFreeMemory(vkdev->vkdevice(), ptr->memory, 0);
        delete ptr;
        return;
    }

    // return to buffer_budgets
    d->idle_bytes += ptr->capacity;
    d->buffer_budgets.push_back(ptr);
}

VkImageMemory* VkStagingAllocator::fastMalloc(int w, int h, int c, size_t elemsize, int /* elempack */)
{
    // staging image is mainly used for storing small piece of dynamic parameters
    // we allocate host memory as a fake image, it's simple and good

    const size_t size = w * h * c * elemsize;

    VkImageMemory* ptr = new VkImageMemory;

    ptr->image = 0;
    ptr->width = w;
    ptr->height = h;
    ptr->depth = c;
    ptr->format = VK_FORMAT_UNDEFINED;
    ptr->memory = 0;
    ptr->bind_offset = 0;
    ptr->bind_capacity = size;

    ptr->mapped_ptr = malloc(size);
    ptr->memory_type_index = (uint32_t)-1;

    ptr->imageview = 0;

    ptr->access_flags = 0;
    ptr->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    ptr->stage_flags = VK_PIPELINE_STAGE_HOST_BIT;
    ptr->command_refcount = 0;

    //     NCNN_LOGE("VkStagingAllocator M %p %d %d %d %d %d", ptr->image, dims, width, height, depth, format);

    return ptr;
}

void VkStagingAllocator::fastFree(VkImageMemory* ptr)
{
    //     NCNN_LOGE("VkStagingAllocator F %p", ptr->image);

    free(ptr->mapped_ptr);

    delete ptr;
}

class VkWeightStagingBufferMemory : public VkBufferMemory
{
public:
    size_t block_index;
};

class VkWeightStagingAllocatorPrivate
{
public:
    struct StagingBlock
    {
        VkBuffer buffer;
        VkDeviceMemory memory;
        void* mapped_ptr;
        uint32_t memory_type_index;
        size_t capacity;
        size_t used;
        size_t live_count;
        bool oversized;
        bool retired;
    };

    size_t buffer_offset_alignment;
    size_t preferred_block_size;
    size_t reusable_block_limit;
    size_t max_cached_blocks;
    size_t max_cached_bytes;
    uint32_t memory_type_bits;
    std::vector<StagingBlock> blocks;

    VkWeightStagingAllocatorPrivate()
        : buffer_offset_alignment(256),
          preferred_block_size(4 * 1024 * 1024),
          reusable_block_limit(16 * 1024 * 1024),
          max_cached_blocks(4),
          max_cached_bytes(16 * 1024 * 1024),
          memory_type_bits(0)
    {
    }

    void destroy_block(const VulkanDevice* vkdev, StagingBlock& b)
    {
        if (b.mapped_ptr)
        {
            vkUnmapMemory(vkdev->vkdevice(), b.memory);
            b.mapped_ptr = 0;
        }
        if (b.buffer)
        {
            vkDestroyBuffer(vkdev->vkdevice(), b.buffer, 0);
            b.buffer = 0;
        }
        if (b.memory)
        {
            vkFreeMemory(vkdev->vkdevice(), b.memory, 0);
            b.memory = 0;
        }
        b.memory_type_index = (uint32_t)-1;
        b.capacity = 0;
        b.used = 0;
        b.live_count = 0;
        b.oversized = false;
        b.retired = false;
    }

    void clear(const VulkanDevice* vkdev)
    {
        // only destroy idle blocks immediately; live blocks are retired and destroyed on last free
        for (size_t i = 0; i < blocks.size(); i++)
        {
            StagingBlock& b = blocks[i];
            if (!b.buffer)
                continue;
            if (b.live_count == 0)
                destroy_block(vkdev, b);
            else
                b.retired = true;
        }
    }

    void destroy_all(const VulkanDevice* vkdev)
    {
        for (size_t i = 0; i < blocks.size(); i++)
        {
            if (blocks[i].buffer)
                destroy_block(vkdev, blocks[i]);
        }
        blocks.clear();
    }

    size_t idle_cached_block_count() const
    {
        size_t count = 0;
        for (size_t i = 0; i < blocks.size(); i++)
        {
            if (blocks[i].buffer && !blocks[i].oversized && blocks[i].live_count == 0)
                count++;
        }
        return count;
    }

    size_t idle_cached_bytes() const
    {
        size_t total = 0;
        for (size_t i = 0; i < blocks.size(); i++)
        {
            if (blocks[i].buffer && !blocks[i].oversized && blocks[i].live_count == 0)
                total += blocks[i].capacity;
        }
        return total;
    }
};

VkWeightStagingAllocator::VkWeightStagingAllocator(const VulkanDevice* _vkdev)
    : VkAllocator(_vkdev), d(new VkWeightStagingAllocatorPrivate)
{
    mappable = true;
    cached = false;

    if (vkdev)
    {
        d->buffer_offset_alignment = std::max(std::max(vkdev->info.buffer_offset_alignment(), vkdev->info.non_coherent_atom_size()), std::max<size_t>(vkdev->info.memory_map_alignment(), 16));
    }
}

VkWeightStagingAllocator::~VkWeightStagingAllocator()
{
    d->destroy_all(vkdev);

    delete d;
}

void VkWeightStagingAllocator::clear()
{
    d->clear(vkdev);
}

VkWeightStagingAllocator::VkWeightStagingAllocator(const VkWeightStagingAllocator&)
    : VkAllocator(0), d(0)
{
}

VkWeightStagingAllocator& VkWeightStagingAllocator::operator=(const VkWeightStagingAllocator&)
{
    return *this;
}

VkBufferMemory* VkWeightStagingAllocator::fastMalloc(size_t size)
{
    // resolve the memory type and its coherence before computing alignment;
    // a fresh allocator has no block yet, so probe with a buffer of the same usage
    if (buffer_memory_type_index == (uint32_t)-1)
    {
        const size_t probe_aligned_size = alignSize(size, (int)d->buffer_offset_alignment);
        const size_t probe_block_size = probe_aligned_size > d->reusable_block_limit ? probe_aligned_size : std::max(d->preferred_block_size, probe_aligned_size);

        VkBuffer probe = create_buffer(probe_block_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!probe)
            return 0;

        VkMemoryRequirements memoryRequirements;
        vkGetBufferMemoryRequirements(vkdev->vkdevice(), probe, &memoryRequirements);
        vkDestroyBuffer(vkdev->vkdevice(), probe, 0);

        buffer_memory_type_index = vkdev->find_memory_index(memoryRequirements.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (buffer_memory_type_index == (uint32_t)-1)
            return 0;

        d->memory_type_bits = memoryRequirements.memoryTypeBits;
        coherent = vkdev->is_coherent(buffer_memory_type_index);
        cached = vkdev->is_cached(buffer_memory_type_index);
    }

    const size_t align = coherent ? 16 : d->buffer_offset_alignment;
    const size_t aligned_size = alignSize(size, (int)align);

    static const bool disable_staging_suballoc = is_vulkan_env_flag_enabled("NCNN_VULKAN_DISABLE_STAGING_SUBALLOC");

    // suballocate from an existing mapped block (bump cursor resets when live_count hits 0)
    size_t chosen = (size_t)-1;
    size_t free_slot = (size_t)-1;
    for (size_t i = 0; i < d->blocks.size(); i++)
    {
        const VkWeightStagingAllocatorPrivate::StagingBlock& b = d->blocks[i];
        if (!b.buffer)
        {
            if (free_slot == (size_t)-1)
                free_slot = i;
            continue;
        }
        if (disable_staging_suballoc)
            continue;
        if (b.oversized || b.retired)
            continue;
        // the block memory type must be compatible with the requested buffer memoryTypeBits
        if (((1u << b.memory_type_index) & d->memory_type_bits) == 0)
            continue;
        if (b.capacity - b.used >= aligned_size)
        {
            chosen = i;
            break;
        }
    }

    if (chosen == (size_t)-1)
    {
        const bool oversized = disable_staging_suballoc || aligned_size > d->reusable_block_limit;
        const size_t block_size = oversized ? aligned_size : std::max(d->preferred_block_size, aligned_size);

        VkWeightStagingAllocatorPrivate::StagingBlock b;
        b.buffer = create_buffer(block_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT);
        if (!b.buffer)
            return 0;

        VkMemoryRequirements memoryRequirements;
        vkGetBufferMemoryRequirements(vkdev->vkdevice(), b.buffer, &memoryRequirements);

        // the block must be bindable to the resolved memory type
        if (((1u << buffer_memory_type_index) & memoryRequirements.memoryTypeBits) == 0)
        {
            NCNN_LOGE("VkWeightStagingAllocator memory type %u unsupported by buffer memoryTypeBits 0x%x", (uint32_t)buffer_memory_type_index, (uint32_t)memoryRequirements.memoryTypeBits);
            vkDestroyBuffer(vkdev->vkdevice(), b.buffer, 0);
            return 0;
        }

        b.memory = allocate_memory(memoryRequirements.size, buffer_memory_type_index);
        if (!b.memory)
        {
            vkDestroyBuffer(vkdev->vkdevice(), b.buffer, 0);
            return 0;
        }

        // ignore memoryRequirements.alignment as we always bind at zero offset
        VkResult bind_ret = vkBindBufferMemory(vkdev->vkdevice(), b.buffer, b.memory, 0);
        if (bind_ret != VK_SUCCESS)
        {
            NCNN_LOGE("vkBindBufferMemory failed %d", bind_ret);
            vkDestroyBuffer(vkdev->vkdevice(), b.buffer, 0);
            vkFreeMemory(vkdev->vkdevice(), b.memory, 0);
            return 0;
        }

        b.mapped_ptr = 0;
        VkResult map_ret = vkMapMemory(vkdev->vkdevice(), b.memory, 0, block_size, 0, &b.mapped_ptr);
        if (map_ret != VK_SUCCESS || !b.mapped_ptr)
        {
            NCNN_LOGE("vkMapMemory failed %d", map_ret);
            vkDestroyBuffer(vkdev->vkdevice(), b.buffer, 0);
            vkFreeMemory(vkdev->vkdevice(), b.memory, 0);
            return 0;
        }

        b.memory_type_index = buffer_memory_type_index;
        b.capacity = block_size;
        b.used = 0;
        b.live_count = 0;
        b.oversized = oversized;
        b.retired = false;

        if (free_slot != (size_t)-1)
        {
            d->blocks[free_slot] = b;
            chosen = free_slot;
        }
        else
        {
            chosen = d->blocks.size();
            d->blocks.push_back(b);
        }
    }

    VkWeightStagingAllocatorPrivate::StagingBlock& b = d->blocks[chosen];

    VkWeightStagingBufferMemory* ptr = new VkWeightStagingBufferMemory;
    ptr->buffer = b.buffer;
    ptr->offset = b.used;
    ptr->capacity = size;
    ptr->memory = b.memory;
    ptr->mapped_ptr = b.mapped_ptr;
    ptr->memory_type_index = b.memory_type_index;
    ptr->access_flags = 0;
    ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    ptr->storage_type = 0;
    ptr->block_index = chosen;

    b.used += aligned_size;
    b.live_count++;

    // NCNN_LOGE("VkWeightStagingAllocator M %p +%lu %lu", ptr->buffer, ptr->offset, ptr->capacity);

    return ptr;
}

void VkWeightStagingAllocator::fastFree(VkBufferMemory* _ptr)
{
    // NCNN_LOGE("VkWeightStagingAllocator F %p", _ptr->buffer);

    if (!_ptr)
        return;

    VkWeightStagingBufferMemory* ptr = static_cast<VkWeightStagingBufferMemory*>(_ptr);

    if (ptr->block_index >= d->blocks.size())
    {
        NCNN_LOGE("FATAL ERROR! VkWeightStagingAllocator fastFree invalid block index %lu", (unsigned long)ptr->block_index);
        delete ptr;
        return;
    }

    VkWeightStagingAllocatorPrivate::StagingBlock& b = d->blocks[ptr->block_index];

    if (!b.buffer || b.buffer != _ptr->buffer)
    {
        NCNN_LOGE("FATAL ERROR! VkWeightStagingAllocator get wild %p", _ptr->buffer);
        delete ptr;
        return;
    }

    if (b.live_count == 0)
    {
        NCNN_LOGE("FATAL ERROR! VkWeightStagingAllocator block %p live count underflow", b.buffer);
        delete ptr;
        return;
    }

    delete ptr;

    b.live_count--;
    if (b.live_count == 0)
    {
        b.used = 0;
        if (b.retired || b.oversized || d->idle_cached_block_count() > d->max_cached_blocks || d->idle_cached_bytes() > d->max_cached_bytes)
        {
            d->destroy_block(vkdev, b);
        }
    }
}

VkImageMemory* VkWeightStagingAllocator::fastMalloc(int /*w*/, int /*h*/, int /*c*/, size_t /*elemsize*/, int /*elempack*/)
{
    return 0;
}

void VkWeightStagingAllocator::fastFree(VkImageMemory* /*ptr*/)
{
}

#if NCNN_PLATFORM_API
#if __ANDROID_API__ >= 26
VkAndroidHardwareBufferImageAllocator::VkAndroidHardwareBufferImageAllocator(const VulkanDevice* _vkdev, AHardwareBuffer* _hb)
    : VkAllocator(_vkdev), hb(_hb)
{
    samplerYcbcrConversion = 0;

    init();
}

VkAndroidHardwareBufferImageAllocator::~VkAndroidHardwareBufferImageAllocator()
{
    if (samplerYcbcrConversion)
    {
        vkdev->vkDestroySamplerYcbcrConversionKHR(vkdev->vkdevice(), samplerYcbcrConversion, 0);
        samplerYcbcrConversion = 0;
    }
}

VkAndroidHardwareBufferImageAllocator::VkAndroidHardwareBufferImageAllocator(const VkAndroidHardwareBufferImageAllocator&)
    : VkAllocator(0)
{
}

VkAndroidHardwareBufferImageAllocator& VkAndroidHardwareBufferImageAllocator::operator=(const VkAndroidHardwareBufferImageAllocator&)
{
    return *this;
}

VkBufferMemory* VkAndroidHardwareBufferImageAllocator::fastMalloc(size_t /*size*/)
{
    return 0;
}

void VkAndroidHardwareBufferImageAllocator::fastFree(VkBufferMemory* /*ptr*/)
{
}

VkImageMemory* VkAndroidHardwareBufferImageAllocator::fastMalloc(int /*w*/, int /*h*/, int /*c*/, size_t /*elemsize*/, int /*elempack*/)
{
    VkResult ret;

    VkExternalFormatANDROID externalFormat;
    externalFormat.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
    externalFormat.pNext = 0;
    externalFormat.externalFormat = bufferFormatProperties.externalFormat;

    VkExternalMemoryImageCreateInfo externalMemoryImageCreateInfo;
    externalMemoryImageCreateInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
    externalMemoryImageCreateInfo.pNext = &externalFormat,
    externalMemoryImageCreateInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;

    VkImageCreateInfo imageCreateInfo;
    imageCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
    imageCreateInfo.pNext = &externalMemoryImageCreateInfo;
    imageCreateInfo.flags = 0;
    imageCreateInfo.imageType = VK_IMAGE_TYPE_2D;
    imageCreateInfo.format = VK_FORMAT_UNDEFINED;
    imageCreateInfo.extent.width = bufferDesc.width;
    imageCreateInfo.extent.height = bufferDesc.height;
    imageCreateInfo.extent.depth = 1;
    imageCreateInfo.mipLevels = 1;
    imageCreateInfo.arrayLayers = 1;
    imageCreateInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageCreateInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageCreateInfo.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    imageCreateInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageCreateInfo.queueFamilyIndexCount = 0;
    imageCreateInfo.pQueueFamilyIndices = 0;
    imageCreateInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImage image = 0;
    ret = vkCreateImage(vkdev->vkdevice(), &imageCreateInfo, 0, &image);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateImage failed %d", ret);
        return 0;
    }

    // setup memory type
    if (image_memory_type_index == (uint32_t)-1)
    {
        image_memory_type_index = vkdev->find_memory_index(bufferProperties.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }

    VkImportAndroidHardwareBufferInfoANDROID importAndroidHardwareBufferInfo;
    importAndroidHardwareBufferInfo.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
    importAndroidHardwareBufferInfo.pNext = 0;
    importAndroidHardwareBufferInfo.buffer = hb;

    VkMemoryDedicatedAllocateInfo memoryDedicatedAllocateInfo;
    memoryDedicatedAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    memoryDedicatedAllocateInfo.pNext = &importAndroidHardwareBufferInfo;
    memoryDedicatedAllocateInfo.image = image;
    memoryDedicatedAllocateInfo.buffer = VK_NULL_HANDLE;

    VkMemoryAllocateInfo memoryAllocateInfo;
    memoryAllocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    memoryAllocateInfo.pNext = &memoryDedicatedAllocateInfo;
    memoryAllocateInfo.allocationSize = bufferProperties.allocationSize;
    memoryAllocateInfo.memoryTypeIndex = image_memory_type_index;

    VkDeviceMemory memory = 0;
    ret = vkAllocateMemory(vkdev->vkdevice(), &memoryAllocateInfo, 0, &memory);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkAllocateMemory failed %d", ret);
        return 0;
    }

    VkBindImageMemoryInfo bindImageMemoryInfo;
    bindImageMemoryInfo.sType = VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_INFO;
    bindImageMemoryInfo.pNext = 0;
    bindImageMemoryInfo.image = image;
    bindImageMemoryInfo.memory = memory;
    bindImageMemoryInfo.memoryOffset = 0;
    ret = vkdev->vkBindImageMemory2KHR(vkdev->vkdevice(), 1, &bindImageMemoryInfo);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkBindImageMemory2KHR failed %d", ret);
        vkDestroyImage(vkdev->vkdevice(), image, 0);
        return 0;
    }

    VkSamplerYcbcrConversionInfoKHR samplerYcbcrConversionInfo;
    samplerYcbcrConversionInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO_KHR;
    samplerYcbcrConversionInfo.pNext = &externalFormat;
    samplerYcbcrConversionInfo.conversion = samplerYcbcrConversion;

    VkImageViewCreateInfo imageViewCreateInfo;
    imageViewCreateInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    imageViewCreateInfo.pNext = &samplerYcbcrConversionInfo;
    imageViewCreateInfo.flags = 0;
    imageViewCreateInfo.image = image;
    imageViewCreateInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    imageViewCreateInfo.format = VK_FORMAT_UNDEFINED;
    imageViewCreateInfo.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    imageViewCreateInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    imageViewCreateInfo.subresourceRange.baseMipLevel = 0;
    imageViewCreateInfo.subresourceRange.levelCount = 1;
    imageViewCreateInfo.subresourceRange.baseArrayLayer = 0;
    imageViewCreateInfo.subresourceRange.layerCount = 1;

    VkImageView imageview = 0;
    ret = vkCreateImageView(vkdev->vkdevice(), &imageViewCreateInfo, 0, &imageview);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateImageView failed %d", ret);
        vkDestroyImage(vkdev->vkdevice(), image, 0);
        vkFreeMemory(vkdev->vkdevice(), memory, 0);
        return 0;
    }

    VkImageMemory* ptr = new VkImageMemory;
    ptr->image = image;
    ptr->memory = memory;
    ptr->imageview = imageview;
    ptr->mapped_ptr = 0;
    ptr->memory_type_index = (uint32_t)-1;
    ptr->access_flags = 0;
    ptr->image_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    ptr->stage_flags = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;

    return ptr;
}

void VkAndroidHardwareBufferImageAllocator::fastFree(VkImageMemory* ptr)
{
    vkDestroyImageView(vkdev->vkdevice(), ptr->imageview, 0);
    vkDestroyImage(vkdev->vkdevice(), ptr->image, 0);
    vkFreeMemory(vkdev->vkdevice(), ptr->memory, 0);

    delete ptr;
}

int VkAndroidHardwareBufferImageAllocator::init()
{
    AHardwareBuffer_describe(hb, &bufferDesc);

    VkResult ret;

    // resolve externalFormat
    bufferFormatProperties.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID;
    bufferFormatProperties.pNext = 0;

    bufferProperties.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
    bufferProperties.pNext = &bufferFormatProperties;

    ret = vkdev->vkGetAndroidHardwareBufferPropertiesANDROID(vkdev->vkdevice(), hb, &bufferProperties);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkGetAndroidHardwareBufferPropertiesANDROID failed %d", ret);
        return -1;
    }

    // setup samplerYcbcrConversion
    VkExternalFormatANDROID externalFormat;
    externalFormat.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
    externalFormat.pNext = 0;
    externalFormat.externalFormat = bufferFormatProperties.externalFormat;

    VkSamplerYcbcrConversionCreateInfoKHR samplerYcbcrConversionCreateInfo;
    samplerYcbcrConversionCreateInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO_KHR;
    samplerYcbcrConversionCreateInfo.pNext = &externalFormat;
    samplerYcbcrConversionCreateInfo.format = VK_FORMAT_UNDEFINED;
    samplerYcbcrConversionCreateInfo.ycbcrModel = bufferFormatProperties.suggestedYcbcrModel;
    samplerYcbcrConversionCreateInfo.ycbcrRange = bufferFormatProperties.suggestedYcbcrRange;
    samplerYcbcrConversionCreateInfo.components = bufferFormatProperties.samplerYcbcrConversionComponents;
    samplerYcbcrConversionCreateInfo.xChromaOffset = bufferFormatProperties.suggestedXChromaOffset;
    samplerYcbcrConversionCreateInfo.yChromaOffset = bufferFormatProperties.suggestedYChromaOffset;
    samplerYcbcrConversionCreateInfo.chromaFilter = VK_FILTER_NEAREST;
    samplerYcbcrConversionCreateInfo.forceExplicitReconstruction = VK_FALSE;

    ret = vkdev->vkCreateSamplerYcbcrConversionKHR(vkdev->vkdevice(), &samplerYcbcrConversionCreateInfo, 0, &samplerYcbcrConversion);
    if (ret != VK_SUCCESS)
    {
        NCNN_LOGE("vkCreateSamplerYcbcrConversionKHR failed %d", ret);
        return -1;
    }

    return 0;
}

int VkAndroidHardwareBufferImageAllocator::width() const
{
    return bufferDesc.width;
}

int VkAndroidHardwareBufferImageAllocator::height() const
{
    return bufferDesc.height;
}

uint64_t VkAndroidHardwareBufferImageAllocator::external_format() const
{
    return bufferFormatProperties.externalFormat;
}
#endif // __ANDROID_API__ >= 26
#endif // NCNN_PLATFORM_API

#endif // NCNN_VULKAN

} // namespace ncnn
