# Vulkan GPU 速度基线

设备：AMD Radeon RX 9070 XT（device 0，Vulkan 1.4.349，64-lane subgroup，15.9 GiB 显存）。
输入：`images/20260326_235031_702.png`，1600×900，经引擎 letterbox 到 640。

计时：C++ `--bench 30`，仅推理，不含图片解码/后处理。同一进程外顺序运行，各项之间短暂冷却；
存在主机负载和显卡频率带来的小幅波动。

| 模型 | CPU FP32 (ms) | Vulkan FP32 (ms) | Vulkan FP16 (ms) | FP16 相对 CPU FP32 |
|---|---:|---:|---:|---:|
| best.pt | 13.18 | 4.84 | 2.58 | 5.1× |
| yolo11n | 15.09 | 4.52 | 2.90 | 5.2× |
| yolo11s | 32.55 | 8.14 | 5.40 | 6.0× |
| yolo11m | 75.98 | 16.45 | 10.75 | 7.1× |
| yolo11l | 96.81 | 21.52 | 16.01 | 6.0× |
| yolo26n | 16.33 | 4.66 | 2.96 | 5.5× |
| yolo26s | 36.29 | 8.33 | 5.46 | 6.6× |
| yolov8n | 12.74 | 4.89 | 2.74 | 4.6× |
| yolov8s | 32.46 | 8.94 | 5.07 | 6.4× |

## 设备能力

`vkprobe` 检查 RX 9070 XT：

- `shaderFloat16=1`、`shaderInt8=1`、`storageBuffer8BitAccess=1`
- `VK_KHR_shader_float16_int8=1`
- `VK_KHR_cooperative_matrix=1`
- cooperative matrix：`M=16 N=16 K=16 A=u8 B=s8 C=s32 R=s32`（以及 u8/u8、s8/s8）

因此硬件具备实现 GPU W8A8 的条件；需要新增 INT8 权重布局、激活量化/反量化、
以及使用 cooperative matrix 的 INT8 卷积 shader。当前 Vulkan 后端只有 FP32/FP16 路径，
`quant=w8a8` 仍只支持 CPU。
