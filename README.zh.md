![ncnn](images/128-ncnn.png)

# ncnn-cuda

[English](README.md) | **简体中文**

[![许可证](https://img.shields.io/badge/license-BSD_3_Clause-blue.svg?style=for-the-badge)](LICENSE.txt)

ncnn-cuda 为 [ncnn](https://github.com/Tencent/ncnn) 提供面向 NVIDIA GPU 的高性能 CUDA 推理后端，沿用 ncnn 的 C++ 接口和标准 `.param`、`.bin` 模型格式。

CUDA 后端支持 **FP32、BF16、FP16** 推理，部分算子支持 **INT8** 量化推理。已跑通 **Ultralytics YOLO26（YOLOv26）** 系列模型和 **MiniMax-H3** 文生音视频测试。

---

## 快速上手

在加载模型前设置 `net.opt.use_cuda = true` 即可启用 CUDA 推理。示例使用一个全零输入张量。实际使用时，请根据模型修改输入尺寸、输入数据和输入输出节点名称。

```cpp
#include "net.h"

int main()
{
    ncnn::Net net;
    net.opt.use_cuda = true;

    if (net.load_param("model.ncnn.param") || net.load_model("model.ncnn.bin"))
        return -1;

    ncnn::Mat in(224, 224, 3);
    in.fill(0.f);

    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("in0", in))
        return -1;

    ncnn::Mat out;
    return ex.extract("out0", out);
}
```

使用 [pnnx](tools/pnnx) 可将 PyTorch、ONNX 或 Caffe 模型转换为 ncnn 格式。实际可用的存储、运算和累加精度取决于算子实现与 GPU 能力。

---

## 编译

在 Windows x64 上安装 CMake、Ninja、CUDA Toolkit 和 cuDNN。将 `CUDA_PATH` 指向 CUDA Toolkit 安装目录，并确保该目录中包含 cuDNN 的头文件和库文件。在 MSVC x64 开发者命令行中执行以下命令。

```shell
git clone --recursive https://github.com/GIBEREZ/ncnn-cuda.git
cd ncnn-cuda
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DNCNN_CUDA=ON -DNCNN_VULKAN=ON
cmake --build build --target ncnn
```

CUDA 和 Vulkan 可以在同一次构建中启用。运行时，每个网络选择一个 GPU 后端。

---

## 已测试的模型与任务

- **[YOLO26](https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA)** 覆盖目标检测、分割、姿态估计等 7 类任务，共 35 个模型。
- **MiniMax-H3** 在 GeForce RTX 4080 SUPER 上，根据一条文本提示生成了 124 帧、分辨率为 832 × 480 的视频和 32 kHz 立体声音频。量化 Gemm 层采用 W4A8，即 4 位权重和 8 位激活。

### YOLO26 性能实测

在 [35 个模型的对比测试](https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA/blob/main/RESULTS.md)中，**33 个模型的 CUDA 平均推理耗时低于 Vulkan**。下表列出 5 个目标检测模型在 640 × 640 输入下的平均耗时。

| 模型 | CPU (ms) | Vulkan (ms) | CUDA (ms) |
| --- | ---: | ---: | ---: |
| YOLO26n | 31.132 | 5.268 | 5.002 |
| YOLO26s | 82.253 | 6.649 | 5.004 |
| YOLO26m | 194.601 | 9.710 | 6.980 |
| YOLO26l | 234.418 | 11.912 | 8.983 |
| YOLO26x | 406.532 | 32.273 | 12.568 |

测试使用 [ncnn-cuda `ba820bf`](https://github.com/GIBEREZ/ncnn-cuda/commit/ba820bfb07cf27b110932db6539076f1ee286c04)，运行环境为 Windows x64、AMD Ryzen 5 7500F（6 线程）和 NVIDIA GeForce RTX 4080 SUPER。三个后端均使用 FP32，批大小为 1。

各后端预热 1 次，再运行 20 次取平均值。GPU 耗时包含输入上传和输出回读。所有后端的耗时均不包含预处理和后处理。

---

## GeForce RTX 4080 SUPER 上的 benchncnn 实测

图中左侧为 **ncnn 上游版 Vulkan**，右侧为 **ncnn-cuda 的 CUDA 后端**。两边均使用 Windows x64 Release 构建，在同一块显卡上运行 `benchncnn` 自带的 35 个模型。按平均推理耗时比较，CUDA 在 13 个模型上更快，Vulkan 在 22 个模型上更快。

**两边的精度设置不同。** Vulkan 在支持的路径上允许使用 FP16 打包、存储和运算。CUDA 对浮点模型使用 FP32。两边均为量化模型启用 INT8 推理。

配置 CMake 时启用 `NCNN_BUILD_BENCHMARK=ON` 并编译 `benchncnn` 目标。在两个构建目录各自的 `benchmark` 子目录中分别运行以下命令。图中两个版本都指定了 GPU 0，上游版使用 Vulkan，ncnn-cuda 使用 CUDA。

```powershell
.\benchncnn.exe 100 6 0 0 0
```

![benchncnn 自带的 35 个模型推理耗时对比，左侧为 Vulkan，右侧为 CUDA，单位为毫秒](images/benchncnn-rtx-4080-super.png)

| 参数（按输入顺序） | 取值 | 含义 |
| --- | ---: | --- |
| `loop_count` | 100 | 每个模型先在 GPU 上预热 10 次，再正式计时 100 次 |
| `num_threads` | 6 | 使用 6 个 CPU 工作线程 |
| `powersave` | 0 | 允许使用全部 CPU 核心 |
| `gpu_device` | 0 | 选择第 1 块 GPU，两边均为 RTX 4080 SUPER |
| `cooling_down` | 0 | 跳过每个模型测试前的 10 秒冷却等待 |

`min`、`max` 和 `avg` 分别表示单次推理的最短、最长和平均耗时，单位为毫秒，数值越低越快。计时范围包括创建提取器、提交输入和取回输出。测试使用合成输入和全零权重。

---

## 许可证

[BSD 三条款许可证](LICENSE.txt)
