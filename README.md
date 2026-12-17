# yolo.cpp

多后端 YOLO 检测推理器：直接读取 Ultralytics `.pt`，在 CPU（内置 SIMD / oneDNN）、HIP（ROCm）和 Vulkan 后端之间切换。不依赖 Python、ONNX、OpenCV 或第三方推理框架。

> 当前主要完善 **Vulkan** 后端，重点是跨厂商调度、算子融合、性能与数值验证；CPU、oneDNN 和 HIP 保持可用。

- 模型：YOLOv8 / YOLO11 / YOLO26，`detect` 头
- 精度：内置 CPU fp32；oneDNN fp16 Conv；HIP/Vulkan fp32、fp16
- 后处理：letterbox(114)、DFL / 直回归 / end2end、NMS
- Python：`ctypes` 绑定，无 pybind11

## 参考项目

- [Ultralytics](https://github.com/ultralytics/ultralytics)：`.pt` 模型结构、YOLOv8/YOLO11/YOLO26 模块语义、Python API 兼容与数值参考。
- [llama.cpp](https://github.com/ggml-org/llama.cpp)：多后端构建组织、HIP/ROCm 工具链处理、Vulkan shader 与调度/调优思路。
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
.\tools\build.ps1 -Backends onednn,vulkan,hip
```

依赖与 SDK 位置：

- HIP：ROCm、hipBLAS、MIOpen（Windows 下 hipDNN 可选；其他平台链接 `hipdnn_backend`），用 `HIP_PATH` / `ROCM_PATH` 或 `-RocmRoot` 指定；架构可用 `-Archs gfx1030,gfx1036`。
- Vulkan：Vulkan 1.3 SDK，用 `VULKAN_SDK` 或 `-VulkanSdk` 指定。
- oneDNN：默认使用 `../oneDNN`，也可用 CMake 参数 `-DYOLO_ONEDNN_SOURCE` / `-DYOLO_ONEDNN_ROOT`；构建还需要 OpenMP。

产物位于 `build/Release/`：`yolo.exe`、`yolocpp.dll`、`ptdump.exe`。手动 CMake：

```powershell
cmake -S . -B build -DYOLO_BACKENDS=vulkan
cmake --build build --config Release
```

## CLI

```powershell
.\build\Release\yolo.exe --model models\yolov8n.pt --image input.ppm --backend cpu
```

常用参数：

| 参数 | 说明 |
|---|---|
| `--image <file.ppm>` | P6 PPM 输入；jpg/png 需先转换 |
| `--backend <name>` | `cpu`、`onednn`、`hip`、`vulkan`；别名 `dnnl`、`vk` |
| `--fp16` | oneDNN/HIP/Vulkan 的 fp16 路径；内置 CPU 会回退 fp32 |
| `--bench <n>` / `--compare` | 计时 / 与 CPU 比较输出 |
| `--dump-graph` / `--quiet` | 打印层摘要 / 只输出检测结果 |

其他常用项包括 `--threads`、`--conf`、`--iou`、`--max`、`--avx512`、`--vk-device`、`--dump-input`、`--dump-layers`、`--json`。完整列表见 `yolo --help`；`yolo --backends` 查看已编入的后端，`yolo --list-devices` 列出 Vulkan 设备。

## 后端

- **内置 CPU**：AVX-512 / AVX2 / SSE4.2 运行时派发，fp32；需要 x86 SSE4.2 或更高 ISA，无 scalar fallback。`--avx512 0` 选择 AVX2 目标，`--no-avx512` 等价。
- **oneDNN**：Conv、MatMul、Softmax 使用 oneDNN；`--fp16` 使用 fp16 Conv 路径；`--cpu-mask` / `YOLO_CPU_MASK` 仅影响该后端。
- **HIP**：默认 MIOpen 卷积（可回退 im2col），`YOLO_HIP_CONV=hipdnn` 启用 hipDNN；支持 fp32/fp16。
- **Vulkan**：内置 SPIR-V shader；支持 fp32/fp16；NVIDIA 默认 32-lane subgroup，AMD/Intel 保留原生宽度；默认 64x64 SIMT Conv schedule（保留少量设备/形状例外）。详细调优见 [docs/vulkan_cross_vendor.md](docs/vulkan_cross_vendor.md)。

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

设备选择、predict 参数和 C ABI 见 [python/README.md](python/README.md)。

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

常用设置：`YOLO_INFO=1`、`YOLO_TRACE=1`、`YOLO_VK_DEVICE=<n|name>`、`YOLO_VK_F16_ACC=0`、`YOLO_HIP_CONV=im2col|hipdnn`。其他实验/诊断开关以源码中的 `getenv("YOLO_...")` 为准；其中部分会故意改变输出，仅用于计时或归因。

## 已知限制

- 只支持 detect 头，输入尺寸固定为 640x640；`.pt` 的 ZIP 条目仅支持 `STORED`。
- 内置 CPU 只有 fp32，且需要 x86 SSE4.2+；oneDNN/HIP/Vulkan 提供 fp16 路径。
- Vulkan 需要 Vulkan 1.3 驱动；HIP 可用性取决于 ROCm、驱动和具体 gfx 架构。
- Python 的 `classes` 过滤、`agnostic_nms=True` 和自定义 `predictor` 尚未实现。
