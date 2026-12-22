# PyTorch CPU/ROCm 精度与性能对照

生成时间：2026-12-12 08:33:04

## 口径

- Golden reference：**PyTorch CPU FP32**
- 候选：PyTorch CPU FP16、PyTorch ROCm FP32、PyTorch ROCm FP16
- 图片：`C:\Users\admin\Pictures`，共 **68** 张，全部参与
- 模型：yolo11n, yolo11s, yolov8n, yolov8s, yolo26n, yolo26s
- PyTorch：2.12.0+rocm7.14.0a20260615；CPU threads=16
- ROCm 设备：AMD Radeon(TM) 610M
- 所有配置 batch=1；计时只包含模型 forward，不含 letterbox、H2D/D2H、后处理或 NMS。
- CPU FP32 与 ROCm FP32 使用 FP32；FP16 项使用 `model.half()` 和 half input。

## 精度汇总

| 模型 | 候选 | min cosine | mean cosine | mean rel-L2 | max rel-L2 | max RMS | max abs |
|---|---|---:|---:|---:|---:|---:|---:|
| yolo11n | torch_cpu_fp16 | 0.999997284417 | 0.999998972681 | 0.1397% | 0.2340% | 0.022528 | 0.759936 |
| yolo11n | torch_rocm_fp32 | 0.999999999999 | 1.000000000000 | 0.0000% | 0.0001% | 0.000011 | 0.000538 |
| yolo11n | torch_rocm_fp16 | 0.999997111185 | 0.999999062433 | 0.1338% | 0.2405% | 0.023301 | 0.810744 |
| yolo11s | torch_cpu_fp16 | 0.999999173364 | 0.999999929553 | 0.0358% | 0.1286% | 0.012561 | 0.503295 |
| yolo11s | torch_rocm_fp32 | 1.000000000000 | 1.000000000000 | 0.0000% | 0.0001% | 0.000008 | 0.000306 |
| yolo11s | torch_rocm_fp16 | 0.999999336459 | 0.999999879911 | 0.0474% | 0.1155% | 0.011258 | 0.888076 |
| yolov8n | torch_cpu_fp16 | 0.999999576789 | 0.999999847103 | 0.0548% | 0.0920% | 0.009236 | 0.264064 |
| yolov8n | torch_rocm_fp32 | 1.000000000000 | 1.000000000000 | 0.0000% | 0.0001% | 0.000009 | 0.000437 |
| yolov8n | torch_rocm_fp16 | 0.999998940446 | 0.999999519802 | 0.0962% | 0.1463% | 0.014689 | 0.362529 |
| yolov8s | torch_cpu_fp16 | 0.999999732622 | 0.999999899631 | 0.0448% | 0.0731% | 0.007520 | 0.219562 |
| yolov8s | torch_rocm_fp32 | 1.000000000000 | 1.000000000000 | 0.0000% | 0.0001% | 0.000006 | 0.000179 |
| yolov8s | torch_rocm_fp16 | 0.999999298135 | 0.999999834499 | 0.0569% | 0.1185% | 0.012358 | 0.745778 |
| yolo26n | torch_cpu_fp16 | 0.999998573653 | 0.999999806577 | 0.0592% | 0.1737% | 0.026622 | 0.487916 |
| yolo26n | torch_rocm_fp32 | 0.999999999998 | 1.000000000000 | 0.0001% | 0.0002% | 0.000033 | 0.000620 |
| yolo26n | torch_rocm_fp16 | 0.999976019540 | 0.999999300096 | 0.1067% | 0.6966% | 0.105866 | 2.267252 |
| yolo26s | torch_cpu_fp16 | 0.999998241326 | 0.999999747671 | 0.0684% | 0.1876% | 0.029495 | 1.202846 |
| yolo26s | torch_rocm_fp32 | 0.999999999980 | 0.999999999999 | 0.0001% | 0.0006% | 0.000106 | 0.003101 |
| yolo26s | torch_rocm_fp16 | 0.999991703318 | 0.999998296611 | 0.1757% | 0.4076% | 0.067812 | 3.510839 |

## 全模型合并精度

| 候选 | min cosine | mean cosine | mean rel-L2 | max rel-L2 | max RMS | max abs |
|---|---:|---:|---:|---:|---:|---:|
| torch_cpu_fp16 | 0.999997284417 | 0.999999700536 | 0.0671% | 0.2340% | 0.029495 | 1.202846 |
| torch_rocm_fp32 | 0.999999999980 | 1.000000000000 | 0.0001% | 0.0006% | 0.000106 | 0.003101 |
| torch_rocm_fp16 | 0.999976019540 | 0.999999315559 | 0.1028% | 0.6966% | 0.105866 | 3.510839 |

## 性能汇总

| 模型 | CPU FP32 | CPU FP16 | ROCm FP32 | ROCm FP16 |
|---|---:|---:|---:|---:|
| yolo11n | 32.824 ms / 30.5 FPS | 2061.842 ms / 0.5 FPS | 39.258 ms / 25.5 FPS | 30.237 ms / 33.1 FPS |
| yolo11s | 58.237 ms / 17.2 FPS | 6815.288 ms / 0.1 FPS | 85.421 ms / 11.7 FPS | 61.040 ms / 16.4 FPS |
| yolov8n | 23.486 ms / 42.6 FPS | 2794.752 ms / 0.4 FPS | 34.199 ms / 29.2 FPS | 24.075 ms / 41.5 FPS |
| yolov8s | 42.141 ms / 23.7 FPS | 8838.983 ms / 0.1 FPS | 75.901 ms / 13.2 FPS | 50.624 ms / 19.8 FPS |
| yolo26n | 46.069 ms / 21.7 FPS | 1850.558 ms / 0.5 FPS | 47.970 ms / 20.8 FPS | 38.662 ms / 25.9 FPS |
| yolo26s | 77.596 ms / 12.9 FPS | 7019.274 ms / 0.1 FPS | 107.598 ms / 9.3 FPS | 81.504 ms / 12.3 FPS |


### ROCm FP16 相对 ROCm FP32 的加速

| 模型 | FP32 ms | FP16 ms | 加速比 |
|---|---:|---:|---:|
| yolo11n | 39.258 | 30.237 | 1.30x |
| yolo11s | 85.421 | 61.040 | 1.40x |
| yolov8n | 34.199 | 24.075 | 1.42x |
| yolov8s | 75.901 | 50.624 | 1.50x |
| yolo26n | 47.970 | 38.662 | 1.24x |
| yolo26s | 107.598 | 81.504 | 1.32x |

## ROCm 相对 CPU FP32 的精度损失

| 模型 | ROCm FP32 min cos | ROCm FP16 min cos | FP16 相对 FP32 的 min-cos 亏损 |
|---|---:|---:|---:|
| yolo11n | 0.999999999999 | 0.999997111185 | 0.000002888815 |
| yolo11s | 1.000000000000 | 0.999999336459 | 0.000000663541 |
| yolov8n | 1.000000000000 | 0.999998940446 | 0.000001059554 |
| yolov8s | 1.000000000000 | 0.999999298135 | 0.000000701865 |
| yolo26n | 0.999999999998 | 0.999976019540 | 0.000023980458 |
| yolo26s | 0.999999999980 | 0.999991703318 | 0.000008296661 |

## 最差图片

| cosine | rel-L2 | max abs | 模型 | 候选 | head | 图片 |
|---:|---:|---:|---|---|---:|---|
| 0.999976019540 | 0.6966% | 2.267252 | yolo26n | torch_rocm_fp16 | 2 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-18_12-29-05.796_3840x2160.png` |
| 0.999991703318 | 0.4076% | 1.868715 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-18_12-28-58.073_3840x2160.png` |
| 0.999993429300 | 0.3634% | 1.242326 | yolo26s | torch_rocm_fp16 | 2 | `C:\Users\admin\Pictures\NevernessToEverness\Cloud\26_09_06_22_44_58.png` |
| 0.999993964575 | 0.3475% | 1.149857 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-11\VRChat_2026-11-08_21-25-56.273_3840x2160.png` |
| 0.999994094403 | 0.3442% | 0.736209 | yolo26s | torch_rocm_fp16 | 2 | `C:\Users\admin\Pictures\VRChat\2026-11\VRChat_2026-11-07_20-24-14.930_3840x2160.png` |
| 0.999994423747 | 0.3346% | 1.409485 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-11\VRChat_2026-11-22_18-32-08.237_7680x4320.png` |
| 0.999994631567 | 0.3496% | 1.140865 | yolo26n | torch_rocm_fp16 | 2 | `C:\Users\admin\Pictures\NevernessToEverness\26_05_24_22_39_06.png` |
| 0.999994917046 | 0.3189% | 1.174770 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-18_12-28-56.482_3840x2160.png` |
| 0.999995302844 | 0.3073% | 1.221762 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-27_23-18-39.459_3840x2160.png` |
| 0.999995431089 | 0.3025% | 1.338972 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\Screenshots\screenshot_2026-04-01_224408.png` |
| 0.999995468558 | 0.3011% | 1.691319 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-18_12-27-58.057_3840x2160.png` |
| 0.999995676053 | 0.2945% | 2.293409 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-17_12-25-58.430_3840x2160.png` |
| 0.999995830987 | 0.2903% | 0.616655 | yolo26s | torch_rocm_fp16 | 2 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-18_12-31-43.009_3840x2160.png` |
| 0.999996014237 | 0.2838% | 1.468014 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-11\VRChat_2026-11-08_22-48-55.820_3840x2160.png` |
| 0.999996410679 | 0.2696% | 1.704837 | yolo26s | torch_rocm_fp16 | 1 | `C:\Users\admin\Pictures\VRChat\2026-10\VRChat_2026-10-18_12-29-03.211_3840x2160.png` |

## 结论

- ROCm FP16 全模型最低 cosine 为 0.999976019540，最大相对 L2 为 0.6966%。
- CPU FP16 全模型最低 cosine 为 0.999997284417，最大相对 L2 为 0.2340%。
- ROCm FP32 相对 CPU FP32 基本是数值等价；FP16 的误差主要来自 half 算子和 MIOpen 自身的归约顺序。
- CPU FP16 在当前 x86 PyTorch 上只有 0.1–0.5 FPS 量级，不具备实用性能，仅用于评估 half 精度敏感性。

## 注意

- 本文件中的 ROCm 全部是 PyTorch ROCm，不含项目自己的 HIP backend。
- 余弦相似度接近 1 时，`1-cos` 与相对 L2 误差近似平方关系；应同时看 rel-L2。
- CPU FP16 是 PyTorch CPU half 算子路径，不等同于 Vulkan packed half2 FMA。
- ROCm 运行包含 MIOpen kernel 选择和其自身的累加顺序。
