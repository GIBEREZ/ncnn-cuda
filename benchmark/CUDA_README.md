# ncnn CUDA benchmarks

## `benchncnn`

**[@futz12](https://github.com/futz12)** ran all 35 built-in models on a GeForce RTX 4060 Laptop GPU and contributed the results in [PR #1](https://github.com/GIBEREZ/ncnn-cuda/pull/1) ([original commit `c217f3e`](https://github.com/GIBEREZ/ncnn-cuda/commit/c217f3e3f198125c7518a7f8a4dbed1cba96625e)).
The run used synthetic inputs and zero-filled weights.

### NVIDIA GeForce RTX 4060 Laptop GPU (CUDA, Intel Core i9-13900HX)

Windows 10 x64, Release build of [`95c0095`](https://github.com/GIBEREZ/ncnn-cuda/commit/95c00953c114f0d9e7e4d6551b601dad3b1c21c1) with CUDA 13.3 (SM 8.9) and NVIDIA driver 610.91.
Each model ran 10 warm-up iterations followed by 100 timed iterations. Latencies are in milliseconds.

```text
.\benchncnn.exe 100 6 0 0 0
[0 NVIDIA GeForce RTX 4060 Laptop GPU]  backend=CUDA  cc=8.9  sm-count=24  async-engines=5  concurrent-kernels=1
[0 NVIDIA GeForce RTX 4060 Laptop GPU]  device  fp16-s/a=1/1  int8-s/a=1/1
[0 NVIDIA GeForce RTX 4060 Laptop GPU]  warp=32  max-threads/block=1024  max-threads/sm=1536  shared-mem/block=48 KiB
[0 NVIDIA GeForce RTX 4060 Laptop GPU]  options  float=FP32  fp16-p/s/u/a=0/0/0/0  int8-p/s/u/a=0/1/0/1  bf16-p/s=0/0
loop_count = 100
num_threads = 6
powersave = 0
gpu_device = 0
cooling_down = 0
          squeezenet  min =    0.73  max =    0.96  avg =    0.78
     squeezenet_int8  min =    0.78  max =    1.12  avg =    0.86
           mobilenet  min =    0.71  max =    1.19  avg =    0.76
      mobilenet_int8  min =    0.63  max =    1.12  avg =    0.72
        mobilenet_v2  min =    0.87  max =    1.38  avg =    0.98
        mobilenet_v3  min =    1.02  max =    1.68  avg =    1.12
          shufflenet  min =    1.88  max =   36.08  avg =    2.39
       shufflenet_v2  min =    0.91  max =    1.48  avg =    1.03
             mnasnet  min =    0.92  max =    1.31  avg =    0.97
     proxylessnasnet  min =    1.07  max =    1.60  avg =    1.19
     efficientnet_b0  min =    1.45  max =   13.85  avg =    1.78
   efficientnetv2_b0  min =    2.85  max =    9.47  avg =    3.41
        regnety_400m  min =    1.62  max =    2.15  avg =    1.75
           blazeface  min =    0.43  max =    0.96  avg =    0.47
           googlenet  min =    2.01  max =    2.97  avg =    2.18
      googlenet_int8  min =    2.14  max =    2.88  avg =    2.31
            resnet18  min =    1.36  max =    1.89  avg =    1.44
       resnet18_int8  min =    1.65  max =    2.50  avg =    1.75
             alexnet  min =    2.48  max =    2.79  avg =    2.62
               vgg16  min =    6.46  max =    8.16  avg =    6.92
          vgg16_int8  min =    4.95  max =    5.44  avg =    5.10
            resnet50  min =    2.61  max =    3.37  avg =    2.72
       resnet50_int8  min =    3.12  max =    4.05  avg =    3.29
      squeezenet_ssd  min =    1.92  max =    2.69  avg =    2.10
 squeezenet_ssd_int8  min =    2.99  max =    3.91  avg =    3.29
       mobilenet_ssd  min =    1.61  max =    2.25  avg =    1.81
  mobilenet_ssd_int8  min =    1.67  max =    2.02  avg =    1.77
      mobilenet_yolo  min =    2.01  max =    2.66  avg =    2.19
  mobilenetv2_yolov3  min =    3.62  max =    4.57  avg =    3.95
         yolov4-tiny  min =    5.74  max =    7.33  avg =    6.50
           nanodet_m  min =    1.94  max =    2.93  avg =    2.14
    yolo-fastest-1.1  min =    1.23  max =    2.27  avg =    1.39
      yolo-fastestv2  min =    1.02  max =    1.48  avg =    1.09
  vision_transformer  min =    6.96  max =    7.72  avg =    7.17
          FastestDet  min =    0.98  max =    1.32  avg =    1.03
```
