<!-- Copyright 2026 GIBEREZ -->
<!-- SPDX-License-Identifier: BSD-3-Clause -->

# CUDA 正确性与性能测试

## 文件与调用关系

```mermaid
flowchart TB
    subgraph Original["腾讯原版 · 独立构建"]
        T0["tests/test_*.cpp"] --> U0["tests/testutil.h 和 .cpp"] --> E0["test_*"]
        P0["tests/perf/perf_*.cpp"] --> V0["tests/perf/perfutil.h 和 .cpp"] --> F0["perf_*"]
    end
    subgraph Cases["tests/CUDA · 普通 C++ 函数"]
        T["test/test_cuda_xxx.cpp"] --> RT["test_CPU_VULKAN_CUDA_all"]
        P["perf/perf_cuda_xxx.cpp"] --> RP["perf_CPU_VULKAN_CUDA_all"]
        P0 -. "只读适配选定用例" .-> RP
    end
    RT --> R["common/runner.cpp · 筛选算子、精度和种子"]
    RP --> R
    R --> U["testutil_cuda.h / .cpp · 用例执行、形状提示、原地与普通路径"]
    U --> D["common/precision.cpp · 输入、权重与精度规则"]
    D --> B["common/backend.cpp · 同一组输入、参数和权重"]
    B --> C["NCNN CPU 参考值"]
    B --> V["backend_vulkan.cpp · VkCompute"]
    B --> G["backend_cuda.cpp · CudaTransfer / CudaCompute"]
    C --> M["common/compare.cpp · 形状、类型、逐通道有效数据"]
    V --> M
    G --> M
    M --> O["common/report.cpp · 明细、汇总、严格判定与 JSON"]
```

## CUDA 流与计时边界

```mermaid
sequenceDiagram
    participant H as 公共执行框架
    participant T as CudaTransfer
    participant S as CudaCompute 绑定的非默认流
    participant CPU as CPU 参考值
    H->>T: 上传权重
    T-->>H: submit_and_wait
    H->>S: record_clone 上传已编码输入
    H->>S: 预热并回读
    H->>CPU: 校验预热结果
    loop 性能模式正式运行 30 次
        H->>S: 原地路径恢复输入
        H->>S: 开始 event
        H->>S: forward 或 forward_inplace，传同一 cmd
        H->>S: 结束 event
        S-->>H: 等待结束 event 并读取耗时
    end
    H->>S: 回读并等待本流
    H->>CPU: 校验最后一次输出
```

正确性模式按需要遍历普通和原地路径，分别执行有、无形状提示的用例。ReLU 另用两个独立的 `CudaCompute` 和两组缓冲区交错提交，检查捕获的内核及两组 CPU 参考结果。

性能模式中，CPU 用 `steady_clock` 计时，Vulkan 对 `submit_and_wait()` 计时。CUDA FIRST 和 CUDA FINAL 是同一实现的两轮均值。只有 CUDA 和 Vulkan 都通过校验，且 UUID 相同，才计算 `VULKAN AVG / CUDA FINAL`。

## 代码边界

| 文件 | 职责 |
| --- | --- |
| `CMakeLists.txt`、`perf_case.cpp.in` | 从两个子目录生成独立函数表。原版 perf 通过私有命名空间只读适配，保留原来的测试程序。 |
| `testutil_cuda.h`、`testutil_cuda.cpp` | 为用例提供 `RandomMat`、`IntArray`、`test_layer` 和 `perf_layer`。统一遍历普通路径、可用的原地路径和形状提示。 |
| `common/options.cpp`、`runner.cpp`、`process.cpp` | 解析选择器，按算子启动独立进程，汇集每个精度的结果。 |
| `common/backend.cpp`、`backend_cuda.cpp`、`backend_vulkan.cpp` | 生成 CPU 参考结果，创建后端流水线，完成设备上传、前向、计时与回读。 |
| `common/precision.cpp`、`compare.cpp` | 按算子配置存储和计算路径，检查维度、打包方式、有效数据及误差。 |
| `common/report.cpp` | 统一判定通过、跳过或失败，写入终端及 JSON 结果。 |
| `test/stream_check.cpp`、`test/support/` | ReLU 双流捕获与 Gemm 调度、量化模型等专项检查。 |

## 使用

在已配置的 Release 构建中启用 `NCNN_BUILD_TESTS`、`NCNN_CUDA` 和 `NCNN_VULKAN`。构建 `test_CPU_VULKAN_CUDA_all` 与 `perf_CPU_VULKAN_CUDA_all` 两个目标。两个程序可以分别运行。

```powershell
test_CPU_VULKAN_CUDA_all.exe --list
test_CPU_VULKAN_CUDA_all.exe "testLayer=relu;tile" FP32=1 FP16=1 BF16=1 --seed=7767517 --details
test_CPU_VULKAN_CUDA_all.exe testLayer=gemm FP32=1 FP16=1 BF16=1 INT8=1 --json=gemm-test.json
perf_CPU_VULKAN_CUDA_all.exe "perfLayer=relu;cuda.relu" FP32=1 --details --strict --json=relu-perf.json
perf_CPU_VULKAN_CUDA_all.exe perfLayer=gemm FP16=1 BF16=1 --summary
```

- 省略筛选器时遍历已启用的套件，默认精度为 FP32。指定精度后只运行值为 1 的项。性能短名优先匹配原版同名用例，`cuda.` 明确指定专属用例。
- `--list` 显示已注册套件及候选精度。只有执行成功的结果才能证明设备精度。原生低精度 CPU 计时缺失时，仍要求已按对应存储精度舍入的 CPU 参考结果。
- `--seed` 控制随机输入，固定模式和原版常量输入保留原值。`--json` 默认保存到当前目录的 `test_cuda.json` 或 `perf_cuda.json`。
- `--strict` 将必测路径缺失、跳过、GPU 无法配对和逐项性能未达标计为失败。参数错误返回 2，运行失败或全程没有有效结果返回 1。失败日志位于 `tests/CUDA/log`。

## 结果字段

`--json` 顶层记录模式、种子、严格模式和总状态。`results` 中以 `kind` 区分普通用例、专项检查、不可用套件及进程异常。耗时单位为毫秒，未测的数据为 `null`。

- `precision` 为命令行请求，`storage`、`operation` 和 `accumulation` 分别表示已核对的存储、运算和累加类型。量化权重与激活类型分开报告。W8A8 可以接收 FP32 激活并在层内量化。
- `first_execution` 和 `final_execution` 记录实际调用路径、命令流句柄、设备端输入输出位宽及主机权重位宽。流句柄仅在当前进程内有意义。ReLU 的专项检查另行捕获计算图，检查内核是否提交到对应流。
- `device_uuid` 记录 CUDA 设备，`same_gpu` 表示 Vulkan UUID 配对成功。只有有效配对才报告 `speedup`。性能模式允许缺少原生低精度 CPU 计时，始终要求有效的 CPU 参考值。
- 参数组合可以在 `--details` 和 `parameters` 中定位。跨版本比较时，应匹配套件、参数、输入形状、pack、精度、种子和设备。

## 新增算子

在 `test/` 和 `perf/` 下分别新建 `test_cuda_<小写算子名>.cpp` 和 `perf_cuda_<小写算子名>.cpp`。沿用文件名对应的命名空间，在其中定义层名和无参 `run()`。CMake 根据文件名生成独立注册表。正确性分组函数用 `test_cuda_<算子>_<参数语义>`，普通调用返回错误码。性能函数用 `perf_<算子>`，由执行框架统一收集结果。新增精度时同步补齐 `common/precision.cpp` 的路径条件和执行精度描述。
