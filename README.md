# ncnn-cuda

ncnn-cuda 基于 [Tencent/ncnn](https://github.com/Tencent/ncnn)，为 NVIDIA GPU 增加 CUDA 推理后端。当前 CUDA 开发和验证范围为 **batch=1、FP32**，以 NCNN CPU 实现为正确性基准。算子覆盖随开发推进，算子在当前设备上的验证结果以相应的 `test_<算子名>` 为准。

## 获取源码

```sh
git clone --recurse-submodules https://github.com/GIBEREZ/ncnn-cuda.git
cd ncnn-cuda
```

已有工作副本可以执行 `git submodule update --init --recursive`。Vulkan 构建使用 `glslang` 子模块，提交指针与同步的 NCNN 上游版本对应。

## 构建 CUDA 后端

下面以 Windows x64 为例。在配置了 MSVC x64 的开发终端中运行命令。安装 CMake、NVIDIA CUDA Toolkit 和 cuDNN，并将 `CUDA_PATH` 指向包含 CUDA 和 cuDNN 头文件及库的工具包目录。

```sh
cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DNCNN_CUDA=ON -DNCNN_VULKAN=OFF -DNCNN_BUILD_TESTS=ON -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF
cmake --build build-cuda --config Release --parallel
```

构建生成 `ncnn` 库和 `ncnn_cuda` 本地调试示例。运行示例前，按本地模型修改 [main.cpp](main.cpp) 中的模型路径和输入形状。CUDA 和 Vulkan 使用各自的构建目录，Vulkan 配置使用 `-DNCNN_CUDA=OFF -DNCNN_VULKAN=ON`。

## 验证算子

```sh
ctest --test-dir build-cuda -C Release -R "test_(relu|binaryop|innerproduct)$" --output-on-failure
```

开发 CUDA 算子时，先通过对应的 CPU/CUDA 一致性测试，再用 Release 构建进行性能测试。通用用法、模型转换和平台配置参见 [NCNN 上游文档](https://github.com/Tencent/ncnn) 和[构建指南](docs/how-to-build/how-to-build.md)。

## 同步 NCNN 上游

本项目保留自己的 `.github/workflows/`。首次同步前，可用 `git remote add upstream https://github.com/Tencent/ncnn.git` 配置上游。同步时从干净的工作区开始，在完成合并提交前把整个工作流目录恢复为合并前的版本。

```sh
git fetch upstream master
git merge --no-ff --no-commit upstream/master
git rm -r -f -- .github/workflows/
git restore --source=HEAD --staged --worktree -- .github/workflows/
git diff --cached --exit-code HEAD -- .github/workflows/
```

工作流目录的暂存差异应为空。解决其余冲突并完成验证后，再提交合并。

## 许可证

[BSD 3-Clause](LICENSE.txt)
