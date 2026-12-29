# yolo.cpp

多后端 YOLO 检测推理器：直接读取 Ultralytics `.pt`，在 CPU（内置 SIMD / oneDNN）、RKNPU（AXRKNPU）、HIP（ROCm）和 Vulkan 后端之间切换。不依赖 Python、ONNX、OpenCV 或第三方推理框架。

> 当前主要完善 **Vulkan** 后端，重点是跨厂商调度、算子融合、性能与数值验证；CPU、oneDNN 和 HIP 保持可用。

- 模型：YOLOv8 / YOLO11 / YOLO26，`detect` 头
- 精度：内置 CPU fp32，AArch64 还可选 fp16；oneDNN fp16 Conv；RKNPU 固定 fp16；HIP/Vulkan fp32、fp16
- 后处理：letterbox(114)、DFL / 直回归 / end2end、NMS
- Python：`ctypes` 绑定，无 pybind11

## 参考项目

- [Ultralytics](https://github.com/ultralytics/ultralytics)：`.pt` 模型结构、YOLOv8/YOLO11/YOLO26 模块语义、Python API 兼容与数值参考。
- [llama.cpp](https://github.com/ggml-org/llama.cpp)：多后端构建组织、HIP/ROCm 工具链处理、Vulkan shader 与调度/调优思路。
- [ncnn](https://github.com/Tencent/ncnn)：Winograd F(4,3) 变换（Copyright 2022 Tencent，BSD-3-Clause）。
- [PyTorch](https://github.com/pytorch/pytorch)：`.pt` zip/pickle/张量存储格式和 CPU/ROCm 精度对照基准。

## 构建

默认只构建内置 CPU 后端：

```powershell
.\tools\build.ps1
```

按需加入其他后端：

```powershell
.\tools\build.ps1 -Backends onednn
.\tools\build.ps1 -Backends vulkan
.\tools\build.ps1 -Backends hip
.\tools\build.ps1 -Backends rknpu
.\tools\build.ps1 -Backends onednn,vulkan,hip,rknpu
```

RKNPU 后端从独立的 AXRKNPU 算子库构建（默认取源码树旁的 `../AXRKNPU`，也可用 `-DYOLO_RKNPU_DIR=<AXRKNPU 源码树>` 指定），仅支持 Linux AArch64。始终使用 FP16 计算，`--fp16` 对它是无操作；`--backend rknpu`（别名 `rknn`）即可运行，`YOLO_RKNPU_NODE=/dev/dri/card1` 可显式指定 DRM 节点。

依赖与 SDK 位置：

- HIP：ROCm、hipBLAS、MIOpen（Windows 下 hipDNN 可选；其他平台链接 `hipdnn_backend`），用 `HIP_PATH` / `ROCM_PATH` 或 `-RocmRoot` 指定；架构可用 `-Archs gfx1030,gfx1036`。
- Vulkan：Vulkan 1.3 SDK，用 `VULKAN_SDK` 或 `-VulkanSdk` 指定。
- oneDNN：默认使用 `../oneDNN`，也可用 CMake 参数 `-DYOLO_ONEDNN_SOURCE` / `-DYOLO_ONEDNN_ROOT`；构建还需要 OpenMP。

产物位于 `build/Release/`：`yolo.exe`、`yolocpp.dll`、`ptdump.exe`。手动 CMake：

```powershell
cmake -S . -B build -DYOLO_BACKENDS=vulkan
cmake --build build --config Release
```

AArch64（Linux 等）直接用 CMake。最低目标为 Cortex-A55（Armv8.2-A + FEAT_FP16），构建会给 AArch64 源码加 `-march=armv8.2-a+fp16 -mtune=cortex-a55`，目标文件允许包含 FP16 算术指令；不使用 `-march=native`：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
```

AArch64 以 Armv8.2-A + FEAT_FP16 为最低目标；`--fp16` 默认使用原生 fp16 FMA 累加内核（`neon+fp16acc`），`YOLO_CPU_F16_ACC=0` 可回退到 fp16 存储 + fp32 累加。

## CLI

```powershell
.\build\Release\yolo.exe --model models\yolov8n.pt --image input.ppm --backend cpu
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--image <file.ppm>` | P6 PPM 输入；jpg/png 需先转换 |
| `--backend <name>` | `cpu`、`onednn`、`hip`、`vulkan`、`rknpu`；别名 `dnnl`、`vk`、`rknn` |
| `--fp16` | fp16 存储：AArch64 内置 CPU、oneDNN、HIP、Vulkan；x86 内置 CPU 会回退 fp32；RKNPU 始终 fp16，忽略该开关 |
| `--bench <n>` / `--compare` | 计时 / 与 CPU 比较输出 |
| `--dump-graph` / `--quiet` | 打印层摘要 / 只输出检测结果 |

其他常用项包括 `--threads`、`--conf`、`--iou`、`--max`、`--cpu`、`--avx512`、`--vk-device`、`--dump-input`、`--dump-layers`、`--json`。完整列表见 `yolo --help`；`yolo --backends` 查看已编入的后端，`yolo --list-devices` 列出 Vulkan 设备。

## 后端

- **内置 CPU**：x86 用 AVX-512 / AVX2 / SSE4.2 运行时派发（需要 SSE4.2 或更高 ISA，无 scalar fallback）；AArch64 最低目标 Cortex-A55（Armv8.2-A + FEAT_FP16），NEON/FP16 算术在编译期启用（目标文件可含 FP16 算术指令），不再在运行时探测 FP16。`--cpu <auto|isa>` 显式选择目标（x86 的 `--avx512 0` 仍等于选择 AVX2）；`--fp16` 在 AArch64 上使用 fp16 存储，默认用 fp16 FMA 累加（`YOLO_CPU_F16_ACC=0` 改用 fp32 累加）；`--compare --fp16` 仍以 CPU fp32 为参考。x86 默认物理核线程；通道 Split 零拷贝视图；Winograd F(2x3)/F(4x3) 为实验路径，默认关闭（`YOLO_CPU_WINO=23|43`）。
- **oneDNN**：Conv、MatMul、Softmax 使用 oneDNN；`--fp16` 使用 fp16 Conv 路径；`--cpu-mask` / `YOLO_CPU_MASK` 仅影响该后端。
- **HIP**：默认 MIOpen 卷积（可回退 im2col），`YOLO_HIP_CONV=hipdnn` 启用 hipDNN；支持 fp32/fp16。
- **RKNPU**：基于 AXRKNPU 的纯 FP16 后端（RK3566/RK3568，Linux AArch64）。算子：Conv（dense/depthwise，含首层 compact C=3、低通道 C=8/N=4、fp32 bias、融合 SiLU）、Add/Concat/Split、MaxPool、Upsample、Sigmoid/SiLU、attention（per-head QK→scale→Softmax→PV）、MatMul/Transpose；权重在 `prepare()` 一次性打包，整图低层任务按节点分块提交，attention 按 head 拆分提交以避免超过 RKNPU 驱动 6 秒单 job 超时。RK3566 CNA 的稠密卷积要求 `W*(C/16-1) <= 2047`，超过时（YOLO11s/YOLO26s 的 `16.C3k2.cv1`：C=512,W=80）后端会自动把输入通道切分、分段卷积后做部分和 Add（并保留融合 SiLU/bias 语义），避免 CNA 内部计数溢出产生静默错误。attention 的 score scale 直接折叠进 `Program::softmax` 的 Exp 预缩放（不再发全张量 scale）；P/V 转置使用 `feature_to_normal` + identity MatMul 快速路径，400×400 转置从约 42 ms 降到约 8 ms，每个 attention head 的 NPU 计算从约 82 ms 降到约 30 ms。Detect 头中 `4+80` 通道的 Concat 没有设备消费者，在 `get()` 回读时按通道拼接。它不需要 `librknnrt.so`/RKNN-Toolkit2，也不会回退 CPU；不支持的 SoC（如当前尚未实现编码器的 RK3588）会在 `prepare()` 报错。`--fp16`/`Meta::fp16` 对输入、权重和激活一律强制 FP16。
- **Vulkan**：内置 SPIR-V shader；支持 fp32/fp16。Winograd F(4,3) 默认用于 3x3s1（`YOLO_VK_WINO=off` 关闭），`YOLO_VK_COOPMAT=1` 启用 cooperative-matrix Winograd GEMM（默认关闭）。Subgroup 默认目标 32-lane，仅当原生宽度不是 32 时请求；`YOLO_VK_SUBGROUP=0|32|64` 可覆盖。默认 64x64 SIMT Conv schedule（保留少量设备/形状例外）。

## Python

```powershell
.\tools\build.ps1 -Target yolo_capi
$env:PYTHONPATH = "python"
$env:YOLO_CPP_DLL = (Resolve-Path .\build\Release\yolocpp.dll).Path
```

```python
from yolocpp import YOLO

model = YOLO("models/yolov8n.pt", backend="cpu", threads=16)
results = model("bus.jpg", conf=0.25, iou=0.7)
for r in results:
    print(r.boxes.xyxy, r.boxes.conf, r.boxes.cls)
```

设备选择用 `list_devices()`：默认枚举 Vulkan 设备，`include_cpu=True` 追加编译进库的 CPU 目标；返回的 `DeviceInfo` 可直接传给 `YOLO(..., device=target)`：

```python
import yolocpp

targets = yolocpp.list_devices(include_cpu=True)
gpu = next((d for d in targets if d.backend == "vulkan"), None)
target = gpu or next((d for d in targets if d.backend == "cpu"), None)
if target is None:
    raise RuntimeError("没有可用推理设备")
model = yolocpp.YOLO("models/yolov8n.pt", backend=target.backend, device=target)
```

`DeviceInfo` 字段、各后端的 `device` 取值、`predict(device=...)` 校验规则、predict 参数和 C ABI 见 [python/README.md](python/README.md) 的“设备选择”等章节。

GitHub Actions 会为 Windows Python 3.10–3.13 构建带 **CPU + Vulkan** 后端的 wheel（不含 HIP）：版本号取自 Git 标签，每次更新 `main` 自动刷新 Releases 中的 `latest`，推送 `v*` 标签时另建版本 Release，也可从 Actions artifacts 下载。

## 验证

```powershell
.\build\Release\yolo.exe --model models\yolov8n.pt --backend vulkan --compare
ctest --test-dir build -C Release --output-on-failure
python -m unittest tests.test_yolocpp -v
```

- `.\tools\regress.ps1`：逐层回归，需要带 Ultralytics 的 Python。
- `python tools\validate_pictures.py --pictures .\pictures --cooldown 5`：Vulkan 图片目录精度对比。
- `python tools\bench_folder.py models\yolov8n.pt .\images 2`：CPU 与 Vulkan 0/1 的目录吞吐基准。

## 调试

常用设置：`YOLO_INFO=1`、`YOLO_TRACE=1`、`YOLO_CPU=neon`（x86 为 `avx512|avx2|sse4.2`）、`YOLO_CPU_F16_ACC=0`、`YOLO_VK_DEVICE=<n|name>`、`YOLO_VK_F16_ACC=0`、`YOLO_VK_WINO=auto|off|43`、`YOLO_VK_COOPMAT=1`、`YOLO_VK_SUBGROUP=0|32|64`、`YOLO_CPU_WINO=23|43`、`YOLO_HIP_CONV=im2col|hipdnn`、`YOLO_RKNPU_NODE=/dev/dri/card1`、`YOLO_RKNPU_CHUNK=<每 job 节点数>`、`YOLO_RKNPU_TRACE=1`。其他实验/诊断开关以源码中的 `getenv("YOLO_...")` 为准；其中部分会故意改变输出，仅用于计时或归因。

## 已知限制

- 只支持 detect 头，输入尺寸固定为 640x640；`.pt` 的 ZIP 条目仅支持 `STORED`。
- x86 内置 CPU 只有 fp32（需要 SSE4.2+）；AArch64 最低要求 Cortex-A55（Armv8.2-A + FEAT_FP16），提供 fp32 与 fp16（默认 fp16 FMA 累加，可用 `YOLO_CPU_F16_ACC=0` 改用 fp32 累加，精度低于 fp32）；oneDNN/HIP/Vulkan 提供 fp16 路径。
- INT8 为实验性功能，不建议使用。
- Vulkan 需要 Vulkan 1.3 驱动；HIP 可用性取决于 ROCm、驱动和具体 gfx 架构。
- RKNPU 后端仅支持 RK3566/RK3568（AXRKNPU 的 RK3588 编码器仍是占位），且始终 FP16：与 fp32 参考的最大输出差会高于 CPU fp16，检测阈值/精度按 FP16 预期；`--compare` 的 `1e-2` 严格阈值可能返回 2（输出仍会打印，不代表推理失败）。RKNPU 驱动在一次 job 超时后可能处于挂起状态，需要重启板子恢复。
- Python 的 `classes` 过滤、`agnostic_nms=True` 和自定义 `predictor` 尚未实现。
- Python 的 `Results.plot()` / `save()` 对 PIL 和 `.ppm` 输入仍按 BGR 处理，存在通道顺序和只读数组问题，详见 [python/README.md](python/README.md) 的“结果”一节。
