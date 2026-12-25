# Python 绑定（`yolocpp`）

`yolocpp` 是基于 `ctypes` 的轻量绑定，API 尽量对齐 Ultralytics。

```python
from yolocpp import YOLO

model = YOLO("models/yolov8n.pt", backend="cpu", threads=16)
results = model("bus.jpg", conf=0.25, iou=0.7)

for r in results:
    r.boxes.xyxy
    r.boxes.conf
    r.boxes.cls
    r.plot()
```

## 安装环境

Windows 预编译 wheel 由 GitHub Actions 为 Python 3.10、3.11、3.12、3.13 构建，包含 **CPU + Vulkan** 后端（不含 HIP）。版本号由 Git 标签决定（例如 `v0.0.1` 对应 `0.0.1`），`main` 上未打标签的构建使用下一个开发版本；每次更新 `main` 会刷新 GitHub Releases 中的 `latest`，推送 `v*` 标签时另建版本 Release。下载对应的 `win_amd64` wheel 后直接安装：

```powershell
uv pip install --python .venv\Scripts\python.exe .\yolocpp-0.0.1-cp312-cp312-win_amd64.whl
```

该 wheel 运行时需要系统提供 `vulkan-1.dll`（通常随显卡驱动安装）。开发环境推荐使用 uv：

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe numpy pillow
```

使用源码目录：

```powershell
$env:PYTHONPATH = "python"
$env:YOLO_CPP_DLL = (Resolve-Path .\build\Release\yolocpp.dll).Path
```

也可以可编辑安装：

```powershell
uv pip install --python .venv\Scripts\python.exe -e python
```

## 构建 DLL

```powershell
.\tools\build.ps1 -Target yolo_capi
.\tools\build.ps1 -Target yolo_capi -Backends vulkan
.\tools\build.ps1 -Target yolo_capi -Backends hip
.\tools\build.ps1 -Target yolo_capi -Backends onednn
.\tools\build.ps1 -Target yolo_capi -Backends vulkan,hip
.\tools\build.ps1 -Target yolo_capi -Backends rknpu
```

产物：

```text
build\Release\yolocpp.dll
```

## 后端与设备

`YOLO(...)` 的构造参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `model` | 必填 | `.pt` 模型路径 |
| `backend` | `"cpu"` | `"cpu"`、`"hip"`、`"vulkan"`、`"rknpu"`，或编译了 oneDNN 时的 `"onednn"`；`"vk"` / `"dnnl"` / `"rknn"` 是别名 |
| `threads` | `0` | 内置 CPU：`0` 使用硬件并发数；oneDNN 使用运行时默认值，除非设置了 `cpu_mask` |
| `fp16` | `False` | fp16 存储/计算开关；AArch64 内置 CPU 最低目标 Cortex-A55（Armv8.2-A + FEAT_FP16），默认 fp16 FMA 累加，`YOLO_CPU_F16_ACC=0` 回退 fp32 累加；x86 内置 CPU 会提示并回退 fp32；`backend="rknpu"` 时强制为 `True`（RK356x NPU 只有 FP16 计算路径） |
| `device` | `-1` | 内置 CPU：`-1=auto`，或 `list_devices(include_cpu=True)` 返回的目标索引（x86 为 0/1/2，AArch64 为 0=NEON）；Vulkan：设备索引或 `DeviceInfo`；HIP/oneDNN/RKNPU 当前忽略此值 |
| `cpu_mask` | `None` | 仅 oneDNN：`int` 或 hex/dec 字符串，临时设置 `YOLO_CPU_MASK`，绑定进程亲和性并按掩码位数覆盖线程数 |

设备在后端创建 `YOLO` 对象时绑定；`device=-1` 表示自动选择。

同一个 YOLO 实例内置实例级锁：多个线程并发调用 predict() 时会依次进入原生推理句柄，避免同时访问同一份输入、scratch 和输出缓冲。不同 YOLO 实例各有独立锁，互不阻塞。

```python
import yolocpp

targets = yolocpp.list_devices(include_cpu=True)
for d in targets:
    print(d.backend, d.index, d.name, d.type, d.isa)

gpu = next((d for d in targets if d.backend != "cpu"), None)
target = gpu or next(d for d in targets if d.backend == "cpu" and d.index == 0)
model = yolocpp.YOLO("models/yolov8n.pt", backend=target.backend, device=target)
```

`list_devices()` 默认只枚举 Vulkan 设备；`include_cpu=True` 会通过 C ABI `yolo_cpu_targets` 追加当前架构编译进库的 CPU 目标。RKNPU 设备不通过 `list_devices()` 枚举，直接使用 `backend="rknpu"`（`device=-1`）；需要指定 DRM 节点时在进程环境里设置 `YOLO_RKNPU_NODE=/dev/dri/card1`。x86 构建有三个：

| 名称 | backend | index | isa |
|---|---|---:|---|
| `CPU (AVX-512)` | `cpu` | `0` | `avx512` |
| `CPU (AVX2)` | `cpu` | `1` | `avx2` |
| `CPU (SSE4.2)` | `cpu` | `2` | `sse4.2` |

AArch64 构建有一个：

| 名称 | backend | index | isa |
|---|---|---:|---|
| `CPU (NEON)` | `cpu` | `0` | `neon` |

每个 `DeviceInfo` 都带 `backend`、`index` 和 `isa` 字段，可直接传给 `YOLO(..., device=target)`。
没有编入 Vulkan 时，默认 `list_devices()` 返回空列表，`list_devices(include_cpu=True)` 返回当前架构的 CPU 目标。

## 输入

| 输入 | 格式 |
|---|---|
| `str` / `Path` | jpg/png 等由 cv2 或 PIL 解码 |
| `.ppm` | 内置 PPM 解析 |
| `numpy.ndarray` | HWC uint8，BGR |
| `PIL.Image` | 自动转换为 RGB |
| list / 生成器 | 批量推理 |

`model(...)` 返回 `list[Results]`，单张图片也是长度为 1 的列表。传入 `stream=True` 时返回
逐张产出的迭代器。

## predict 参数

`model.predict(...)` 和 `model(...)` 接受常见的 Ultralytics 风格参数：

| 参数 | 默认值 | 当前行为 |
|---|---:|---|
| `conf` | `0.25` | 置信度阈值 |
| `iou` | `0.7` | NMS IoU，和 Ultralytics 默认值一致；旧版 `yolocpp` 是 `0.45`，属于变更点 |
| `max_det` | `300` | 最多返回检测数 |
| `imgsz` | `None` | 可传 `640` 或 `[640, 640]`，必须等于引擎构图尺寸；当前引擎固定为 640，传其他值会报错 |
| `device` | `None` | 可选一致性检查；实际设备在构造 `YOLO` 时绑定。CPU 请传 `None` 或对应的 `DeviceInfo`（数值 CPU index 已在构造时使用，传给 `predict` 会被拒绝）；GPU 已绑定具体索引时，传入索引必须与其一致 |
| `half` | `None` | 可选；必须与构造参数 `fp16` 一致 |
| `classes` | `None` | 仅为签名兼容保留；当前只支持 `None`，其他值抛 `NotImplementedError` |
| `agnostic_nms` | `False` | 仅为签名兼容保留；当前只支持 `False`，传 `True` 抛 `NotImplementedError` |
| `stream` | `False` | `True` 时返回逐张结果的迭代器 |
| `verbose` | `False` | 是否打印检测摘要 |
| `keep_img` | `True` | `yolocpp` 扩展：是否在 `Results` 中保留原图引用 |
| `predictor` | `None` | 仅为签名兼容保留；当前只支持 `None`，其他值抛 `NotImplementedError` |

引擎的 backend、设备、输入尺寸和 fp16 在构造时固定；不能在推理阶段切换，修改这些项需要重新创建 `YOLO`。
当前 `imgsz` 固定为 640；不匹配的 `imgsz`、`half` 或 `device` 参数会报错，未列出的关键字参数也会抛 `TypeError`。

## CPU 设备与 SIMD 档位

CPU 目标不作为函数参数，而是由 `list_devices(include_cpu=True)` 返回的独立设备。x86 上是 AVX-512、AVX2、SSE4.2，AArch64 上是 NEON：

```python
import yolocpp

targets = [d for d in yolocpp.list_devices(include_cpu=True) if d.backend == "cpu"]
by_isa = {d.isa: d for d in targets}

model = yolocpp.YOLO("models/yolov8n.pt", backend="cpu", device=targets[0])
# 需要指定档位时按 isa 选取，例如 x86 的 by_isa["avx512"] 或 AArch64 的 by_isa["neon"]
```

- CPU `device` 编码：`-1=auto`；x86 为 `0=AVX-512`、`1=AVX2`、`2=SSE4.2`；AArch64 为 `0=NEON`；
- x86 显式选择 SSE4.2 而 CPU 不支持时直接报错；选择 AVX-512/AVX2 时只向更低 SIMD 档位回退，不再提供 scalar 内核；AArch64 的 NEON/FP16 最低目标为 Cortex-A55（Armv8.2-A + FEAT_FP16），目标文件可含 FP16 算术指令；实际选中的内核显示在 backend 名称中；
- 每个 CPU backend 实例持有自己的 kernel 选择，同一进程中可以同时创建不同目标或 fp16/fp32 实例；
- AArch64 CPU 的 `fp16=True` 使用 fp16 存储，默认用 fp16 FMA 累加（最低 Cortex-A55）；`YOLO_CPU_F16_ACC=0` 改用 fp32 累加；x86 CPU 仍回退 fp32；
- CLI 用 `--cpu <isa>` 选择 CPU 目标；x86 的 `--avx512 0|1` 和 `--no-avx512` 仍可用，AArch64 上传入会报错；
- `YOLO_CPU` 只作为 `device=-1/auto` 的调试覆盖（x86：`avx512|avx2|sse4.2`，AArch64：`neon`），显式 CPU 设备优先生效；
- `onednn` 后端的 ISA 选择由其自身配置控制。

## 结果

```python
r = model("bus.jpg")[0]

r.boxes.xyxy      # (N,4) float32
r.boxes.conf      # (N,)
r.boxes.cls       # (N,) int64
r.boxes.xywh
r.names
r.orig_shape
r.plot()
r.save("out.png")
```

`r.plot()` 返回画好框的 BGR `numpy.ndarray`；`r.save(path)` 把该图写到文件。

`keep_img=False` 可减少批量推理时的原图内存；此时 `boxes`、`conf`、`cls`、`orig_shape` 仍可用，但 `plot()` / `save()` 会因为 `orig_img is None` 而报错。默认 `keep_img=True` 与 Ultralytics 保留原图的用法一致。

## 生命周期

```python
with YOLO("models/yolov8n.pt", backend="cpu") as model:
    results = model("bus.jpg")
```

也可以显式 `del model`。内部通过 `yolo_close()` 释放模型和后端。

## DLL 查找

从 wheel 安装时，`yolocpp.dll` 已位于 `yolocpp` 包目录中，不需要额外设置路径。从源码运行时按以下顺序查找：

1. `YOLO_CPP_DLL`
2. `yolocpp` 包安装目录
3. 仓库根目录下的 `build/Release`、`build-ci/Release`、`build-vk/Release` 及对应 `build` 目录
4. `build-hip/Release`、`build-hip`、`build-hip-104/Release`
5. `./build/Release`、`./build-vk/Release`

HIP 构建额外需要 ROCm DLL 搜索路径：

```powershell
$env:YOLO_CPP_DLL_DIRS = "D:\Data\rocm-10.4\bin"
```

多个目录用 `;` 分隔。

在 Windows 上，绑定还会自动把 `PATH` 中能找到 ROCm / Vulkan 运行库的目录加入 DLL 搜索路径；`YOLO_CPP_DLL_DIRS` 用于显式补充。

## C ABI 对应关系

| Python | C ABI |
|---|---|
| `YOLO(...)` | `yolo_open_ex2(model, backend, threads, fp16, device)`；CPU `device` 为 `-1` 或 `yolo_cpu_targets` 的索引，传入 `cpu_mask` 时临时设置 `YOLO_CPU_MASK` |
| `list_devices(include_cpu=...)` | `yolo_list_devices(buf, len)` 与 `yolo_cpu_targets(buf, len)`（`include_cpu=True` 时追加 CPU 目标） |
| `model.names` / `nc` / `imgsz` / `end2end` / `max_det_default` | `yolo_names` / `yolo_meta` |
| `model(...)` | `yolo_detect(...)` |
| `model.output_shapes()` / `model.raw_outputs()` | `yolo_output_count` / `yolo_output_shape` / `yolo_output_data` |
| `model.bench(...)` | `yolo_bench(...)`；只测 backend `run()`，不含读图、letterbox、回读和 NMS |
| `del model` / `with` | `yolo_close(handle)` |
| 错误信息 | `yolo_last_error()` |

`model.output_shapes()` 和 `model.raw_outputs()` 返回最近一次 `predict()` / `model(...)` 保存的原始检测头输出。

检测结果数组为 `[n][6]`：

```text
x1, y1, x2, y2, score, cls
```
