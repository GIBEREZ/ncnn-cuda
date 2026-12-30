![ncnn](images/128-ncnn.png)

# ncnn-cuda

**English** | [简体中文](README.zh.md)

[![License](https://img.shields.io/badge/license-BSD_3_Clause-blue.svg?style=for-the-badge)](LICENSE.txt)

ncnn-cuda adds a high-performance CUDA backend to [ncnn](https://github.com/Tencent/ncnn) for inference on NVIDIA GPUs.
It uses the ncnn C++ API and the standard `.param` and `.bin` model files.
The backend supports **FP32, BF16 and FP16**, with **INT8** support for selected operators.
CUDA inference has been tested with **Ultralytics YOLO26** and **MiniMax-H3**.

ncnn-cuda 为 [ncnn](https://github.com/Tencent/ncnn) 提供面向 NVIDIA GPU 的高性能 CUDA 推理后端，沿用 ncnn 的 C++ 接口和 `.param`、`.bin` 模型格式。
支持 **FP32、BF16、FP16** 推理，部分算子支持 **INT8** 量化推理。已跑通 **YOLO26（YOLOv26）** 系列模型和 **MiniMax-H3** 文生音视频测试。

---

## Quick Start

[main.cpp](main.cpp) enables CUDA before loading the bundled SqueezeNet v1.1 [model](examples/squeezenet_v1.1.param) and [weights](examples/squeezenet_v1.1.bin).
It passes a zero-filled 224 × 224 × 3 tensor to `data` and reads 1,000 class probabilities from `prob`.

```cpp
#include "net.h"

int main()
{
    ncnn::Net net;
    net.opt.use_cuda = true;

    if (net.load_param("examples/squeezenet_v1.1.param") ||
        net.load_model("examples/squeezenet_v1.1.bin"))
        return -1;

    ncnn::Mat in(224, 224, 3);
    in.fill(0.f);

    ncnn::Extractor ex = net.create_extractor();
    if (ex.input("data", in))
        return -1;

    ncnn::Mat out;
    return ex.extract("prob", out);
}
```

Run this example from the repository root so it can find the model files in `examples/`. It returns `0` on success without printing the scores.

Use [pnnx](tools/pnnx) to convert PyTorch, ONNX or Caffe models to ncnn. Available storage, arithmetic and accumulation precisions depend on the operator and GPU.

---

## Build

For Windows x64, install CMake, Ninja, the CUDA Toolkit and cuDNN. Set `CUDA_PATH` to the toolkit directory and make sure it includes the cuDNN headers and libraries. Run the following commands in an x64 MSVC developer shell.

```shell
git clone --recursive https://github.com/GIBEREZ/ncnn-cuda.git
cd ncnn-cuda
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DNCNN_CUDA=ON -DNCNN_VULKAN=ON
cmake --build build --target ncnn_cuda
.\build\ncnn_cuda.exe
```

Building `ncnn_cuda` also builds the `ncnn` library. To build only the library, run `cmake --build build --target ncnn`.

CUDA and Vulkan can be built together. Select one GPU backend per network.

---

## Model and Workload Coverage

- **[YOLO26](https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA)** — 35 models across seven tasks, including object detection, segmentation and pose estimation.
- **MiniMax-H3** — A single text prompt generated 124 frames at 832 × 480 and 32 kHz stereo audio on a GeForce RTX 4080 SUPER. The run used W4A8 for quantized Gemm layers.

### YOLO26 benchmark

The table shows mean inference latency for the five YOLO26 object detectors at 640 × 640. All three backends used FP32 with a batch size of 1.

| Model | CPU (ms) | Vulkan (ms) | CUDA (ms) |
| --- | ---: | ---: | ---: |
| YOLO26n | 30.676 | 5.410 | 2.369 |
| YOLO26s | 74.870 | 6.307 | 3.556 |
| YOLO26m | 185.473 | 18.048 | 6.225 |
| YOLO26l | 231.924 | 21.334 | 8.010 |
| YOLO26x | 449.011 | 30.242 | 13.698 |

We tested a Windows x64 Release build based on [`1b495c8b`](https://github.com/GIBEREZ/ncnn-cuda/commit/1b495c8b088a85cdc972345ba1acdcac559a8005) with local changes to reuse CUDA pinned host memory and read results directly into the output `Mat`. The CPU used six threads on an AMD Ryzen 5 7500F. Both GPU backends ran on the same NVIDIA GeForce RTX 4080 SUPER.

Each backend ran one warm-up followed by 20 timed runs per model. GPU timings include input upload and output readback. All timings exclude preprocessing and postprocessing.

Vulkan latency varied across runs for YOLO26m, YOLO26l and YOLO26x. Their median latencies were 20.869, 13.876 and 21.613 ms, respectively. The means above include all 20 samples.

The earlier [35-model benchmark](https://github.com/GIBEREZ/YOLOV26_NCNN_CUDA/blob/main/RESULTS.md) covers all seven tasks and used [`ba820bf`](https://github.com/GIBEREZ/ncnn-cuda/commit/ba820bfb07cf27b110932db6539076f1ee286c04).

---

## benchncnn on the GeForce RTX 4080 SUPER

The screenshot compares **upstream ncnn with Vulkan (left)** and **ncnn-cuda with CUDA (right)** on the same GPU. Both runs used Windows x64 Release builds and the 35 model graphs bundled with `benchncnn`. CUDA had lower mean latency on 28 models and Vulkan on 7.

**Precision settings differ.** The Vulkan build enabled FP16 packing, storage and arithmetic where supported. The CUDA build used FP32 for floating-point models. Both enabled INT8 inference for quantized models.

Build the `benchncnn` target with `NCNN_BUILD_BENCHMARK=ON`. Run the same command from each build's `benchmark` directory. For these builds, GPU 0 selects Vulkan in upstream ncnn and CUDA in ncnn-cuda.

```powershell
.\benchncnn.exe 100 6 0 0 0
```

![Vulkan on the left and CUDA on the right, showing latency in milliseconds for 35 benchncnn models](images/benchncnn-rtx-4080-super.png)

| Argument in order | Value | Meaning |
| --- | ---: | --- |
| `loop_count` | 100 | Timed runs per model after 10 GPU warm-up runs |
| `num_threads` | 6 | CPU worker threads |
| `powersave` | 0 | Allow all CPU cores |
| `gpu_device` | 0 | First GPU, the RTX 4080 SUPER in both runs |
| `cooling_down` | 0 | Skip the 10-second pause before each model |

`min`, `max` and `avg` give the minimum, maximum and mean latency per inference in milliseconds. Lower is faster. The timer includes extractor creation, input submission and output retrieval. The benchmark uses synthetic inputs and zero-filled weights.

---

## License

[BSD 3 Clause](LICENSE.txt)
