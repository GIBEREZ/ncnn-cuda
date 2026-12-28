# 非标准 CUDA 算子

开启 `NCNN_CUDA` 后，CMake 自动扫描本目录的直接子文件。新增算子无需修改标准层列表，也无需调用 `Net::register_custom_layer`。

以模型中的 `MyOp` 为例，文件名前缀使用算子名的小写形式。

| 文件 | 内容 |
| --- | --- |
| `myop_cuda.h` | 在 `namespace ncnn` 中声明 `class MyOp_cuda : public Layer`。 |
| `myop_cuda.cpp` | 实现构造、参数和前向接口，构造时设置 `support_cuda = true`。 |
| `myop_cuda.cu` | 使用调用方的 `CudaCompute` 提交设备计算。只处理张量元数据或共享数据时可以省略。 |

沿用标准 CUDA 算子的开发规范。非标算子按项目约定验证 CUDA 输出，无需提供 CPU 或 Vulkan 实现及对照测试。算子名不能与标准层、`CustomBit` 或 `LayerType` 重名。

配置时可看到以下日志。

```text
-- Non strandard Detected CUDA layer for 'myop', registering myop_cuda.cu/.h
```

在文本模型里使用区分大小写的 `MyOp`，加载模型前设置 `net.opt.use_cuda = true`。也可以直接调用 `ncnn::create_layer_cuda("MyOp")`。

非标层按文件名排序，编号排在全部标准层之后。增删或重命名非标层可能改变非标编号，使用数字编号的二进制模型需与构建时的层表匹配。
