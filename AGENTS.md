# AGENTS.md

## 项目目标

本项目是在 **NCNN** 基础上开发的 **CUDA 后端实现**。

当前项目已经完成 CUDA 后端所需的基础设施，包括但不限于：

* CUDA 后端基础框架；
* CMake / 编译系统配置；
* CUDA 相关编译选项；
* 后端注册及必要的工程配置；
* 已有部分 CUDA 代码及算子实现可作为参考。

因此，后续开发工作的重点**不是重新设计 CUDA 后端框架或修改构建系统**，而是：

1. 阅读现有项目源码，理解 NCNN 算子的 CPU 实现及 CUDA 后端架构；
2. 按照现有架构逐步补充缺失的 CUDA 算子；
3. 保证 CUDA 算子与 NCNN CPU 算子计算结果一致；
4. 对实现完成的算子进行性能测试；
5. 在保证正确性的前提下优化 CUDA Kernel；
6. 保持代码高性能、清晰、可维护，并与现有项目风格一致。

---

## 1. 当前阶段的硬性范围

当前阶段 CUDA 算子实现统一限制为：

```text
batch = 1
dtype = FP32
```

即：

* **仅考虑 batch = 1；**
* **默认且仅要求 FP32；**
* 暂时不要求 batch > 1；
* 暂时不要求 FP16；
* 暂时不要求 BF16；
* 暂时不要求 INT8；
* 不应为了支持上述暂不要求的功能而增加额外复杂度。

如果原始 NCNN 算子支持更多 batch 或数据类型，当前 CUDA 实现仍然优先完成：

```text
Batch 1 + FP32
```

版本。

除非用户后续明确提出，否则不要主动扩展到其他精度或 batch 模式。

---

## 2. 基本工作原则

在开始实现任何算子前，必须先阅读项目源码。

不要假设项目结构、CUDA 接口、Tensor 布局、Allocator、Stream、数据类型或算子注册方式。

应优先从仓库已有代码中确认这些信息。

重点参考：

* 对应算子的 NCNN CPU 实现；
* 已有 CUDA 算子的实现；
* CUDA backend 基类及公共工具；
* Tensor / Mat 数据结构；
* CUDA 内存管理代码；
* CUDA Stream 管理方式；
* 算子注册机制；
* `test_xxx` 测试代码；
* benchmark 相关代码；
* CMake 中已有 CUDA target 的组织方式。

核心原则：

> **优先模仿仓库中已经存在且工作正常的实现，而不是引入新的框架或设计。**

除非实现算子确实需要，否则不要修改：

* 项目整体架构；
* CUDA backend 初始化代码；
* CMake 主体结构；
* 公共 Tensor 接口；
* 公共 Allocator；
* 算子注册框架。

---

## 3. 算子实现标准流程

收到实现某个算子的任务后，默认完整流程为：

```text
阅读源码
    ↓
找到 CPU/reference 实现
    ↓
找到相似 CUDA 算子
    ↓
确认 batch=1 / FP32 下的算子语义
    ↓
实现 CUDA 算子
    ↓
编译
    ↓
执行 test_xxx
    ↓
确认 CPU 与 CUDA 结果一致
    ↓
执行性能测试
    ↓
根据 benchmark / profiler 优化
    ↓
再次执行 test_xxx
    ↓
再次执行 benchmark
    ↓
报告结果
```

**不允许跳过 `test_xxx` 直接进行性能测试。**

---

## 4. 阅读 CPU/reference 实现

首先找到对应 NCNN 算子的 CPU 实现，并确认：

* 输入数量；
* 输出数量；
* 输入 Tensor shape；
* 输出 Tensor shape；
* 参数含义；
* padding / stride / dilation 等行为；
* broadcasting 规则；
* inplace 行为；
* 数据布局；
* pack 规则；
* 边界条件；
* 特殊 fast path。

CPU 实现是 CUDA 实现的**功能语义基准**。

不要仅根据算子名称自行推断行为。

当前只需要重点分析：

```text
batch = 1
FP32
```

对应的执行路径。

其他精度和 batch 模式可以暂不实现。

---

## 5. 阅读已有 CUDA 算子

实现新算子之前，应寻找结构相近的已有 CUDA 算子作为参考。

重点确认：

* `.cu` / `.cpp` 文件组织；
* Kernel 写法；
* Kernel launch 方式；
* grid / block 计算方式；
* CUDA Stream 获取方式；
* Tensor device pointer 获取方式；
* 输出 Tensor 分配方式；
* error check 方式；
* 算子注册方式；
* 测试代码组织方式。

新增实现应尽可能保持一致。

不要重新创建另一套 CUDA backend 编程模型。

---

## 6. 正确性是性能测试的前置条件

**任何算子必须先通过 CPU/CUDA 一致性测试，之后才能进行性能测试。**

对于算子 `xxx`，必须执行对应的：

```bash
test_xxx
```

例如：

```bash
test_relu
test_convolution
test_pooling
```

具体可执行文件名称以当前仓库实际生成结果为准。

测试的核心目标是：

```text
NCNN CPU implementation
        vs
CUDA implementation
```

确认二者输出一致。

### 强制规则

如果：

```text
test_xxx FAILED
```

则该算子视为**尚未完成**。

此时：

* 不得宣称算子实现正确；
* 不得进行最终性能结论；
* 应优先定位 CPU/CUDA 输出差异；
* 修复后重新执行 `test_xxx`。

只有：

```text
test_xxx PASSED
```

后，才能进入正式 benchmark 阶段。

---

## 7. test_xxx 测试要求

每次实现或修改算子后，都需要执行对应的：

```bash
test_xxx
```

测试至少需要验证：

```text
CPU Result == CUDA Result
```

浮点结果允许合理误差。

推荐比较方式：

```text
abs(cuda - cpu) <= atol + rtol * abs(cpu)
```

FP32 的具体误差阈值应参考项目已有测试框架和算子数值特性。

不要为了让测试通过而任意放宽误差范围。

### 测试输入

当前统一：

```text
batch = 1
dtype = FP32
```

在此基础上，应覆盖尽可能有代表性的输入，包括：

* 小尺寸 Tensor；
* 常规尺寸 Tensor；
* 较大 Tensor；
* 非整齐尺寸；
* width / height / channel 非 block size 整数倍；
* 最小合法尺寸；
* 不同算子参数组合；
* 边界参数。

不需要为了 batch > 1 或 FP16 专门添加测试。

---

## 8. 修改 Kernel 后必须重新运行 test_xxx

性能优化不能破坏正确性。

因此每次对 Kernel 进行实质性修改后，都应重新执行：

```bash
test_xxx
```

特别是以下优化后：

* vectorized load/store；
* shared memory；
* warp primitive；
* loop unroll；
* thread mapping 修改；
* block size 修改；
* 一个线程处理多个元素；
* Kernel fusion；
* fast math；
* 改变计算顺序；
* 减少中间结果；
* inplace 优化。

标准流程是：

```text
修改 Kernel
    ↓
编译
    ↓
test_xxx
    ↓
PASS
    ↓
benchmark
```

而不是：

```text
修改 Kernel
    ↓
benchmark
    ↓
发现很快
    ↓
再考虑正确性
```

---

## 9. CUDA Kernel 实现要求

CUDA 实现优先考虑：

* memory coalescing；
* 减少 global memory transaction；
* 减少重复计算；
* 减少不必要的 host-device synchronization；
* 减少 kernel launch；
* 控制 register 使用；
* 控制 shared memory 使用；
* 提高 occupancy；
* 避免严重 warp divergence；
* 合理使用 vectorized load/store；
* 避免不必要的临时 Tensor；
* 避免频繁 cudaMalloc/cudaFree；
* 复用项目现有 allocator / workspace 机制。

当前默认：

```text
input dtype  = float
output dtype = float
batch        = 1
```

因此不需要为了 FP16/BF16/INT8 引入额外 template dispatch。

在没有明确收益的情况下，也不需要为了未来可能支持多 dtype 而提前过度抽象。

优先级：

```text
CPU/CUDA 结果一致
    >
稳定性
    >
性能
    >
通用性
    >
未来扩展
```

---

## 10. Kernel Launch

block size 不要随意硬编码而不给出依据。

对于普通 element-wise Kernel，可以优先参考项目已有实现，例如：

```cpp
constexpr int BLOCK_SIZE = 256;
```

grid 根据实际 workload 计算。

必须正确处理：

```text
N % BLOCK_SIZE != 0
```

Kernel 内必须有合法边界判断，例如：

```cpp
const int i = blockIdx.x * blockDim.x + threadIdx.x;

if (i >= n)
    return;
```

二维 / 三维 Tensor 应根据实际数据布局选择：

* flatten；
* 2D grid；
* 3D grid。

不要为了形式对应 Tensor 维度而机械使用多维 grid。

---

## 11. 避免不必要的同步

除测试和 benchmark 代码外，不应随意加入：

```cpp
cudaDeviceSynchronize();
```

或：

```cpp
cudaStreamSynchronize();
```

正常算子执行应尽可能保持 CUDA 异步执行模型。

同步主要允许用于：

* `test_xxx` 中 CPU 读取 GPU 输出；
* benchmark 精确计时；
* CUDA error/debug；
* 项目已有执行模型明确要求同步的场景。

---

## 12. CUDA 错误处理

Kernel launch 后按照项目已有方式进行错误检查。

如果项目已有：

```text
CUDA_CHECK
CUDA_KERNEL_CHECK
CUDA error helper
```

必须优先复用。

不要重复实现另一套 CUDA error handling。

不要为了检查 Kernel 每次都加入不必要的：

```cpp
cudaDeviceSynchronize()
```

---

## 13. 性能测试

**只有对应的 `test_xxx` 已通过，才进行性能测试。**

每完成一个 CUDA 算子，都需要完成：

```text
test_xxx correctness
+
benchmark
```

当前 benchmark 同样只考虑：

```text
batch = 1
FP32
```

不要求测试：

```text
batch > 1
FP16
BF16
INT8
```

---

## 14. Benchmark 输入规模

Benchmark 不应只测试一个 shape。

根据算子特点选择：

```text
Small
Medium
Large
```

三类规模。

例如 element-wise 算子可以测试：

```text
1K elements
64K elements
1M elements
16M elements
```

CNN 算子应优先选择真实网络中常见的：

```text
C x H x W
```

shape，并固定：

```text
N = 1
```

---

## 15. Benchmark 方法

GPU Kernel benchmark 不得直接使用普通 CPU wall-clock 包围异步 Kernel 后得出结论。

优先使用：

```cpp
cudaEvent_t start;
cudaEvent_t stop;
```

基本流程：

```text
warmup
    ↓
record start
    ↓
运行 N 次
    ↓
record stop
    ↓
synchronize event
    ↓
计算平均时间
```

推荐：

```text
warmup >= 10 次
benchmark >= 100 次
```

如果算子本身耗时较长，可合理减少 iteration。

最终至少报告：

```text
average latency
```

---

## 16. Benchmark 不计入初始化开销

算子性能测试原则上只测试实际计算阶段。

除非明确测试端到端性能，否则不要把以下操作计入 Kernel benchmark：

* CUDA context 初始化；
* 第一次 lazy initialization；
* host memory allocation；
* device memory allocation；
* CPU -> GPU 数据拷贝；
* GPU -> CPU 数据拷贝；
* Tensor 随机数据生成；
* 测试框架初始化。

---

## 17. 性能对比

至少应该能够记录 CUDA 算子的实际耗时。

条件允许时，可比较：

```text
NCNN CPU
vs
CUDA
```

但要注意：

> CPU/CUDA 计算结果一致性由 `test_xxx` 负责验证，benchmark 不应替代 correctness test。

优化 Kernel 时必须进行：

```text
Before
vs
After
```

对比。

不能仅报告优化后的时间。

---

## 18. Release 模式

性能测试必须使用 Release / optimized build。

禁止使用 Debug build 得出性能结论。

应检查不存在：

```text
-O0
```

等明显影响性能的设置。

同时不要为了 benchmark 随意修改已经完成的 CMake 基础配置。

---

## 19. Profiling

当 Kernel 性能明显异常时，可以使用 profiler 分析。

重点关注：

* Kernel Duration；
* Memory Throughput；
* DRAM Throughput；
* L2 Hit Rate；
* Occupancy；
* Warp Stall；
* Register Usage；
* Shared Memory Usage；
* Kernel Launch Overhead。

Profiler 不是每个算子的强制要求。

应优先通过 benchmark 判断是否值得继续优化。

---

## 20. 优化策略

优化顺序优先考虑：

### 20.1 减少工作量

检查：

* 重复计算；
* 不必要的数据转换；
* 不必要的中间 Tensor；
* 可以合并的计算。

### 20.2 优化内存访问

检查：

* global load/store 是否连续；
* 是否存在重复读取；
* 是否能够 vectorized access；
* 是否合理使用 shared memory。

### 20.3 优化线程映射

根据 benchmark 尝试：

* block size；
* grid layout；
* thread mapping；
* 每线程处理多个元素。

### 20.4 算术优化

根据实际需要考虑：

* intrinsic；
* FMA；
* loop unroll；
* vector operation。

当前阶段不需要考虑：

```text
half
half2
BF16
INT8
```

相关优化。

---

## 21. 不进行无依据的大规模重构

实现一个算子时，不要顺便：

* 重写整个 CUDA backend；
* 替换 allocator；
* 修改所有算子接口；
* 重构整个 CMake；
* 引入大型第三方库；
* 修改大量与当前算子无关的代码；
* 提前设计 FP16 / INT8 通用框架。

如果发现基础设施问题：

1. 判断是否真的阻塞当前算子；
2. 暂停算子实现
3. 提出基础设施问题报告
4. 给出修改建议，询问用户是否修改

---

## 22. 代码质量要求

代码应满足：

* 与nihui原作者与GIBEREZ该项目作者风格保持一致性
* 高性能；
* 易读；
* 易维护；
* 行为明确；
* 尽量低复杂度；
* 与项目已有代码风格一致。

避免：

* 无意义 abstraction；
* 过度 template；
* 为 FP32 单路径建立复杂 dtype dispatch；
* 魔法数字；
* 无意义代码复制；
* 未使用变量；
* debug 输出；
* 注释掉的大段旧代码。

关键优化应注释：

```text
为什么这样实现
```

而不是逐行描述代码本身。

---

## 23. 算子完成标准

一个算子只有同时满足以下条件才视为完成：

* [ ] 已阅读对应 NCNN CPU/reference 实现
* [ ] 已阅读相似 CUDA 算子实现
* [ ] CUDA FP32 实现已经完成
* [ ] 当前实现限定 batch = 1
* [ ] 可以正常编译
* [ ] 算子已经正确注册
* [ ] 正常 shape 可以执行
* [ ] 边界 shape 可以执行
* [ ] 已执行对应 `test_xxx`
* [ ] `test_xxx` 中 CPU 与 CUDA 输出一致
* [ ] 没有明显 CUDA runtime error
* [ ] 没有明显越界访问
* [ ] 已完成 warmup 后的性能测试
* [ ] benchmark 使用 Release build
* [ ] 已记录测试 shape
* [ ] 已记录 CUDA latency
* [ ] 如进行了优化，存在优化前后数据
* [ ] 优化后重新执行过 `test_xxx`
* [ ] 没有无关的大规模代码修改
* [ ] 实现符合仓库已有代码风格

**只实现了 Kernel，但没有通过 `test_xxx`，不能标记为完成。**

**通过 `test_xxx` 但没有完成性能测试，也不能标记为完整完成。**

---

## 24. 每次任务的最终报告

完成一个算子后，需要给出简洁报告。

### Implemented

```text
Operator:
Files changed:
Batch: 1
Data type: FP32
Supported shapes/modes:
```

### Correctness

必须明确写出：

```text
Test executable: test_xxx
CPU reference: NCNN CPU implementation
CUDA implementation: PASS / FAIL
Test cases:
Max error:
```

例如：

```text
Correctness:
  test_relu: PASS
  CPU vs CUDA: PASS
  dtype: FP32
  batch: 1
  max_abs_error: 0
```

如果 `test_xxx` 未通过，应直接说明失败原因，不得报告为完成。

### Performance

```text
GPU:
Build: Release
Batch: 1
Data Type: FP32
Warmup:
Iterations:

Shape              CUDA Time
----------------------------
...                ...
```

如果进行了优化：

```text
Shape          Before       After       Speedup
------------------------------------------------
...            ...          ...         ...
```

### Notes

说明：

* 当前限制；
* 尚未支持的模式；
* 特殊实现；
* 潜在性能瓶颈。

默认当前限制应包含：

```text
batch > 1: not considered
FP16: not considered
BF16: not considered
INT8: not considered
```

---

## 25. 收到算子任务时的默认行为

当用户只说：

```text
实现 XXX 算子
```

无需再次询问范围。

默认就是：

```text
batch = 1
FP32
```

并自动完成：

```text
1. 搜索 XXX 的 NCNN CPU 实现
2. 阅读对应 CPU/reference 逻辑
3. 搜索类似 CUDA 算子
4. 实现 batch=1 FP32 CUDA 版本
5. 编译
6. 执行 test_xxx
7. 对比 CPU 和 CUDA 输出
8. 若失败，定位并修复
9. test_xxx PASS 后执行 benchmark
10. 根据性能结果进行必要优化
11. 优化后重新执行 test_xxx
12. 再次 benchmark
13. 汇报 correctness 和 performance
```

不需要再次询问用户是否：

* 做正确性测试；
* 执行 `test_xxx`；
* 对比 CPU/CUDA；
* 做 benchmark；
* 阅读 CPU 源码。

这些均属于默认任务。

---

## 26. 禁止行为

以下行为视为不符合本项目开发要求：

```text
只写 CUDA Kernel，不运行 test_xxx
```

```text
test_xxx 失败后继续宣称实现完成
```

```text
没有 CPU/CUDA 一致性验证就报告性能结果
```

```text
为了未来支持 FP16/INT8 而显著增加当前 FP32 实现复杂度
```

```text
主动花费大量时间处理 batch > 1
```

```text
benchmark 后修改 Kernel，却不重新运行 test_xxx
```

```text
使用 Debug build 得出性能结论
```

```text
为了一个算子大规模修改 CUDA backend 或 CMake
```

```text
发现基础设施有问题时修改非算子部分代码
```

```text
在用户不允许的情况下修改基础设施代码
```

```text
引入第三方库
```

---

## 27. 核心原则

本项目当前阶段遵循：

> **当前只实现 batch = 1。**

> **当前默认且只要求 FP32。**

> **先读 NCNN CPU 源码，再写 CUDA。**

> **CPU 实现是 CUDA 算子功能语义的 reference。**

> **每个算子必须执行对应的 `test_xxx`。**

> **只有 `test_xxx` 确认 CPU/CUDA 结果一致后，才能进行正式性能测试。**

> **Kernel 每次经过重要性能优化后，都必须重新执行 `test_xxx`。**

> **所有性能优化都必须有 benchmark 数据支撑。**

> **优先复用现有 CUDA backend，不重复建设基础设施。**

> **当前目标是把 batch=1、FP32 算子做正确、做快、做稳定，而不是提前追求全精度和全 batch 覆盖。**
