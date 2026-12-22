# Vulkan 跨厂商调度默认值

日期：2026-12-14

## 背景

此前 Vulkan 后端的所有调优都只在 RTX 5070 Laptop（NVIDIA，subgroup 32）和 Radeon 610M（RDNA2 核显，Wave64）上做过，于是有两个“在 NVIDIA 上成立”的默认值被当成了通用规则：

- 除了 AMD 核显，一律用 `VK_EXT_subgroup_size_control` 把计算 subgroup 固定为 32；
- 非 NVIDIA 独显一律走 `OC x NPQ` schedule table（`32x256` / `64x128` / `128x128` / `256x128`）。

在 AXWork 上第一次测了两块非 NVIDIA 独显：

| 设备 | 架构 | 规模 | 原生 subgroup |
|---|---|---|---:|
| AMD Radeon RX 6800 XT | RDNA2，16 GB | 72 CU | 64 |
| Intel Arc A380 | Xe HPG，5.9 GB | 1024 shaders | 32 |

两块卡都把这两个默认值判成了负优化，其中 Intel 那条是数量级的。

## 问题 1：subgroup 一律强制 32

Intel Xe 上请求 32 lane 的 subgroup 会让驱动按更窄的 SIMD 宽度编译 kernel。A380 上的实测（表仍走 `auto`，只改 subgroup）：

| 模型 | 精度 | 强制 32 | 原生 |
|---|---|---:|---:|
| yolo11n | fp16 | 29.80 ms | **10.18 ms** |
| yolo11n | fp32 | 86.21 ms | **14.72 ms** |
| yolo11s | fp16 | 71.85 ms | **19.53 ms** |
| yolo11s | fp32 | 247.91 ms | **27.02 ms** |
| yolo11m | fp16 | 207.65 ms | **51.04 ms** |
| yolo11m | fp32 | 657.39 ms | **57.03 ms** |

即 2.9×（yolo11n fp16）到 11.5×（yolo11m fp32）。

AMD 上这条规则本来就是无意义的：610M 早就按核显特殊处理保留 Wave64（25.4 ms vs 25.7 ms），而 6800 XT 上强制 32 与原生持平（yolo11n fp16 3.16 ms vs 3.17 ms，yolo11m fp16 9.75 ms vs 9.79 ms）。

## 问题 2：auto 调度表

`auto` 原来对“非 NVIDIA、非核显、CU > 4”的设备启用 schedule table。staging 矢量化 + 10x10 halo 复用之后，这张表在实测中已经全面落后于 64x64：

| 设备 | 模型 | auto（表） | 64x64 |
|---|---|---:|---:|
| RX 6800 XT | yolo11n | 3.16 | **2.93** |
| RX 6800 XT | yolo11s | 4.94 | **4.82** |
| RX 6800 XT | yolo11m | 9.80 | **9.79** |
| RX 6800 XT | yolov8n | 3.02 | **2.90** |
| RX 6800 XT | yolo26n | 3.63 | **3.01** |
| Arc A380 | yolo11n | 10.13 | **9.82** |
| Arc A380 | yolo11s | 19.72 | **19.40** |
| Arc A380 | yolo11m | 51.05 | 51.40 |
| Arc A380 | yolov8n | 9.72 | 9.80 |
| Arc A380 | yolo26n | 11.27 | **10.33** |

`128x128` 在 A380 上尤其差：yolo11n fp16 22.23 ms，是 64x64 的 2.3 倍。Intel 和 AMD 上唯一还成立的例外仍是 610M 的 80x80 3x3 检测头（`128x128`），保留为逐形状规则。

## 修复

- `src/backend_vulkan.cpp`：`want_subgroup` 只在 `vendorID == 0x10de` 时保持 32，其他厂商一律原生；`YOLO_VK_SUBGROUP=<width>` 仍可强制。
- `src/backend_vulkan.cpp`：`auto` 去掉 schedule table 分支，统一 64x64（外加保留的 AMD 核显检测头例外）；`YOLO_VK_SIMT_TILE` / `YOLO_VK_SIMT_NODE_TILES` 仍可强制表项。
- `CMakeLists.txt`：补回 `YOLO_VK_EXP` 用到的两个消融 SPIR-V（`conv_gemm_simt_conv_nogather_f32`、`..._nobstage_f32`）。之前只有旧构建目录里残留的 `.spv` 才凑得出来，clean configure 会直接链接失败。

## 性能

640x640、预热后 20 次 × 3 轮取中位数、单位 ms；RX 6800 XT 的整段收益来自 tile 修复（subgroup 修复对它无影响），Arc A380 两者叠加。

| 设备 | 模型 | 精度 | 修复前 | 修复后 |
|---|---|---|---:|---:|
| RX 6800 XT | yolo11n | fp16 | 3.14 | **2.92** |
| RX 6800 XT | yolo11n | fp32 | 5.63 | **4.44** |
| RX 6800 XT | yolo11s | fp16 | 4.92 | **4.83** |
| RX 6800 XT | yolo11s | fp32 | 11.55 | **8.40** |
| RX 6800 XT | yolo11m | fp16 | 9.75 | 9.78 |
| RX 6800 XT | yolo11m | fp32 | 20.93 | **16.22** |
| RX 6800 XT | yolov8n | fp16 | 3.03 | **2.91** |
| RX 6800 XT | yolov8n | fp32 | 6.62 | **4.77** |
| RX 6800 XT | yolo26n | fp16 | 3.60 | **3.03** |
| RX 6800 XT | yolo26n | fp32 | 5.79 | **4.42** |
| Arc A380 | yolo11n | fp16 | 29.80 | **9.77** |
| Arc A380 | yolo11n | fp32 | 86.21 | **12.21** |
| Arc A380 | yolo11s | fp16 | 71.85 | **19.54** |
| Arc A380 | yolo11s | fp32 | 247.91 | **23.83** |
| Arc A380 | yolo11m | fp16 | 207.65 | **51.40** |
| Arc A380 | yolo11m | fp32 | 657.39 | **56.45** |
| Arc A380 | yolov8n | fp16 | 27.69 | **9.96** |
| Arc A380 | yolov8n | fp32 | 149.22 | **13.87** |
| Arc A380 | yolo26n | fp16 | 34.20 | **10.33** |
| Arc A380 | yolo26n | fp32 | 81.17 | **12.14** |

换算成实际算力（conv FLOP 取自图：yolo11n 6.45、yolo11s 21.42、yolo11m 67.89、yolov8n 8.74、yolo26n 5.33 GFLOP）：

| 设备 | yolo11n | yolo11s | yolo11m |
|---|---:|---:|---:|
| RX 6800 XT fp16 | 2.21 TF | 4.43 TF | 6.94 TF |
| RTX 5070 Laptop fp16 | 1.90 TF | 3.97 TF | 6.53 TF |
| Arc A380 fp16 | 0.66 TF | 1.10 TF | 1.32 TF |
| Radeon 610M fp16 | 0.27 TF | 0.37 TF | 0.43 TF |

## 正确性

`--compare`（对 CPU AVX-512）在修复后的两块卡上都跑过：RX 6800 XT yolo11n fp32 三层 `6.962e-05 / 1.030e-04 / 1.173e-04`，A380 `2.766e-05 / 3.433e-05 / 5.341e-05`，`cos=1.000000`。tile 只改调度，修复前后输出逐值一致。

## 观测

- 帧时间几乎全在 Conv 上：RX 6800 XT fp16 yolo11n 的 2.78 ms 里 Conv 占 97.2%，A380 的 9.0 ms 里占 95.8%。dispatch、拷贝、barrier 这些在前几轮已经压到噪声以下。
- 6800 XT 的 fp16 算力与 RTX 5070 同档（6.94 TF vs 6.53 TF，yolo11m），两者都只有各自 fp16 峰值的约 17%，说明瓶颈是 conv kernel 的访存与铺 tile，而不是峰值 FMA。
- fp32/fp16 耗时比值：RTX 5070 为 1.09~1.12，RX 6800 XT 为 1.52~1.74，Arc A380 为 1.06~1.25。NVIDIA 上 fp32 几乎不比 fp16 慢，说明那一侧的帧本来就不是算力受限；RDNA2 没有 packed fp32，比值接近理论值。
- 610M 与 5070 的代码路径不受这两处修复影响，README 里的旧数据继续有效。

## 复现

```powershell
# 远端部署（本机 -> AXWork）
tar -czf - src tools python docs CMakeLists.txt README.md |
  ssh AXWork tar -xzf - -C D:/bench/yolo-vk
ssh AXWork "powershell -NoProfile -ExecutionPolicy Bypass -File D:\bench\yolo-vk\tools\build.ps1 -Backends vulkan -BuildDir build-vk"
ssh AXWork "powershell -NoProfile -ExecutionPolicy Bypass -File D:\bench\yolo-vk\tools\bench_axwork.ps1"
```

`tools/bench_axwork.ps1` 会按设备 × 模型 × 精度跑 3 轮 `--bench 20` 并打印中位数；`YOLO_VK_SUBGROUP`、`YOLO_VK_SIMT_TILE` 可以在同一脚本里做 A/B。

## 依据

- Khronos Vulkan Guide, Subgroups：workgroup 与 subgroup 宽度、子群运算的关系。
  https://docs.vulkan.org/guide/latest/subgroups.html
- `VK_EXT_subgroup_size_control` 规范：允许把计算 subgroup 固定到 32/64，但实际生成的 SIMD 宽度由驱动决定。
  https://registry.khronos.org/vulkan/specs/latest/man/html/VK_EXT_subgroup_size_control.html
- AMD RDNA Performance Guide：Wave32/Wave64 的取舍与 occupancy。
  https://gpuopen.com/learn/rdna-performance-guide/
