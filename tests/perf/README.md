# perf_all

`perf_all.exe` 按 CMake 生成的 `layer_type_enum.h` 列出算子。每个用例在各后端预热 10 次，再计时 10 次并取算术平均值。表格列名为 `CPU-avg`、`Vulkan-avg` 和 `CUDA-avg`，单位为毫秒。测试使用 batch=1、FP32。

现有 `perf_*` 用例与汇总程序共用参数和输入。常见逐元素算子另有一组默认参数用例。没有接入性能测试用例的算子三列显示 `None`。已有用例的算子遇到后端实现或设备不可用，或者运行失败时，相应列显示 `FAIL`。

在配置好 MSVC x64、Ninja、CUDA Toolkit 和 glslang 子模块的开发终端里，从仓库根目录运行。

```powershell
./benchmark/build_backend_comparison.ps1 -PerfAll
./build-benchmark-cuda/Debug/perf_all.exe
./build-benchmark-cuda/Debug/perf_all.exe ReLU
```

两个后端由同一份测试源码构建。运行时把 `perf_all.exe` 和 `perf_all_vulkan.exe` 放在同一目录。Debug 版用于功能验证，正式测量使用 `-Config Release` 构建。

CPU 计时采用原有算子测试的计时方法。Vulkan 计时覆盖单次命令提交并等待完成，CUDA 使用 CUDA event。GPU 输入上传和原地算子的输入还原位于计时区间外。
