# oneDNN CPU 后端性能优化记录（2026-12-20）

## 结论

在分支 `perf/onednn-night-20261220` 上完成 8 个可回退提交。相对起始提交
`87117b1025ca5e55db5ab12250621e2358b2d690`，同一台机器、同一固定输入、同一
8 线程 / CPU 亲和性条件下：

- **fp32：2.25–2.39×**（yolo11n 30.12 → 12.99 ms，yolo11s 61.71 → 27.42 ms，
  yolo26n 31.32 → 13.12 ms，yolo26s 64.77 → 28.24 ms，yolov8n 27.21 → 11.80 ms）
- **fp16：10.66–12.32×**（yolo11n 183.14 → 15.46 ms，yolo11s 350.63 → 32.89 ms，
  yolo26n 197.20 → 16.01 ms，yolo26s 385.59 → 34.08 ms，yolov8n 155.00 → 14.29 ms）
- 所有模型 fp32 `--compare` 相对内置 CPU 参考均通过（最大绝对误差 9.25e-5–3.66e-4）；
  fp16 相对 CPU fp32 的全层最差 cosine 为 0.999994024、最差相对 L2 为 0.3531%，
  均通过事先设定的 `min_cos >= 0.9999`、`rel_l2 <= 0.5%` 门限。
- 最终代码提交：`1c34cba760018b9bf8c38a3c56fb9a02e6c9bd2f`（本报告单独提交）。

代码 diff 摘要（相对 `87117b1`，不含本报告）：
`4 files changed, 629 insertions(+), 104 deletions(-)`，即
`CMakeLists.txt`（+3/-1）、`src/backend_onednn.cpp`（+465/-103）、
`src/onednn_f16_simd.cpp`（+146）、`src/onednn_f16_simd.h`（+15）。

只修改了 oneDNN CPU 后端路径：`CMakeLists.txt`、
`src/backend_onednn.cpp`、新增 `src/onednn_f16_simd.{h,cpp}`。未修改
Vulkan/HIP/Windows ML、模型文件、oneDNN 上游源码或其他后端文件。

## 环境与基准方法

- 机器：Windows，AMD Ryzen 9 9955HX，16 物理核 / 32 逻辑线程；Windows 拓扑查询
  显示逻辑处理器按 `(0,1), (2,3), ...` 成对为 SMT 兄弟，16 个 core 中索引
  `0,2,...,30` 每个取一条线程。正式测量显式使用：
  - `--backend onednn --threads 8 --cpu-mask 0x00005555`
  - `0x00005555` 即 CCD0 的 8 个物理核各一条线程；第二轮扫描确认 6/8/12/16 核、
    8 核 16 SMT 中，当前最终实现仍以 8 核 0x5555 最优。
- 构建：`tools/build.ps1 -Backends onednn -BuildDir build-onednn-night -Config Release`
  （Windows SDK 读取需提权）。oneDNN v3.16.0，静态链接，OpenMP runtime。
- 固定输入：`build-onednn-night/fixed-input.ppm`（640×640 确定性 P6 图像）。
- 计时：CLI `--image ... --bench 1`，每次进程内先执行 1 次 warmup，再计时 1 次；
  解析 `inference: N ms`，**不包含**模型加载、letterbox/预处理和后处理。每个模型/
  精度 11 个独立采样；旧/新二进制交错运行（ABBA），无并行重 CPU 任务。报告每样本
  中位数、最小值/最大值和样本标准差。
- `build-onednn-night/bench_models.ps1`、`compare_dumps.py`、所有完整 JSON/日志和
  golden 层输出都在被 gitignore 的 `build-onednn-night/` 下，不在提交中。

## 基线剖析

起始 `yolo11n` fp32 约 30.3 ms：Conv 总计约 13.1 ms（含每层 2 次 reorder），
Concat 6.64 ms、Add 3.61 ms、MaxPool 2.60 ms、Split 2.34 ms、Upsample 1.45 ms、
Transpose 0.35 ms；局部单线程算子合计约 57% 延迟。

起始 `yolo11n` fp16 约 183 ms：本机 oneDNN 没有可用的 f16 Conv primitive（verbose
确认 `conv_f16=0`，实际回退为 f32 Conv），但每个节点用标量分支循环做
`f32→f16→f32`，导致 Conv 节点计时约 121.5 ms、Concat 约 26.5 ms；同时
`core.h` 的共享 `fp16_to_fp32` 会把 half 次正规数缩小一半。`stream_.wait()` 在
oneDNN CPU OMP stream 中是立即返回的 no-op（上游 `cpu_stream.hpp`），因此没有
“删除每节点 wait”的收益，未做该项改动。

优化后最终 `yolo11n` profile（`--bench 5 --top 20`）：
- fp32 约 12.78 ms：Conv 10.52 ms（81.8%）、Concat 1.09 ms、Split 0.44 ms、
  Add 0.32 ms、MaxPool 0.07 ms、Transpose 0.06 ms。
- fp16 约 15.71 ms：Conv 12.19 ms（76.1%）、Concat 2.08 ms、Split 0.64 ms、
  Add 0.34 ms；其余算子均低于 0.25 ms。
- oneDNN verbose（含 prepare + warmup + 计时 run）的 reorder 事件由 522 降到 360；
  按运行时部分估算，单次推理的 reorder 约由 174 降到 93。

## 提交与增量结果

以下增量倍率均为相邻提交同条件、交错基准的中位数比值；数值改动除 F16C 修正
外均先验证逐层 bitwise 一致。

| 提交 | 改动 | 独立验证 | 增量中位加速（3 模型 fp32；fp16） |
|---|---|---|---|
| `a316e84` | Concat/Split 连续 `memcpy`（含按 batch stride） | yolo11n/11s/26n × 双精度全层 bitwise | 1.235–1.252×；1.033–1.036× |
| `21725dd` | 运行时 AVX2+F16C 转换单元；精确 IEEE half 反转换；并行大张量转换 | fp32 不变；fp16 相对 fp32 过门限；标量/F16C 后验 bitwise | fp32 ~1.00×；fp16 5.954–6.575× |
| `902972d` | Add/Sub/Mul/Div/Silu/Sigmoid 并行；2× nearest Upsample 快路径 | 全模型逐层 bitwise | 1.218–1.243×；1.172–1.206× |
| `760a9ab` | MaxPool 改用 oneDNN pooling；Concat/Split 通道平面并行拷贝 | 全模型逐层 bitwise | 1.169–1.176×；1.172–1.200× |
| `ed58cad` | 兑现图构建器已有的 Concat sink：Conv 直写 Concat 通道偏移，`get()` 支持读取 | 全模型逐层 bitwise；`--dump-node` sink0/1 逐字节一致 | 1.006–1.026×；1.009–1.024× |
| `174ee14` | Conv 两阶段规划；兼容 Conv→Conv 直接复用 oneDNN blocked 缓冲区；唯一写入者保护；fp16 blocked 原位舍入 | 全模型逐层 bitwise；native-only `--dump-node` 对照旧路径逐字节一致 | 1.229–1.276×；1.205–1.246× |
| `22ba21e` | attention `{0,1,3,2}` Transpose 32×32 cache tile + OpenMP；通用 perm 预计算逆映射并行 | 全模型逐层 bitwise；Transpose 约 0.37→0.06 ms | 15 样本 yolo11n 1.034×；fp16 1.018×；其余 5 组合 1.014–1.044×（9 样本中 yolo11n fp32 单次 0.993×为噪声） |
| `1c34cba` | 修正无 F16C 环境标量回退不会跳过前缀，并读取 AVX2 CPUID leaf 7；仅无 F16C 时生效 | 强制标量构建与 F16C 在 3 模型×24 层 bitwise | 本机 F16C 路径性能不变 |

## 最终交错基准（基线 `87117b1` vs 最终 `1c34cba`）

条件：固定 640×640 PPM、`--threads 8 --cpu-mask 0x00005555`、每样本
warmup 1 次 + 计时 1 次、每模型/精度 11 样本、ABBA 交错。单位 ms，括号为
`[min, max]`，`sd` 为样本标准差。

| 模型 | 精度 | 基线中位 [min,max] | 最终中位 [min,max] | 加速比 |
|---|---:|---:|---:|---:|
| yolo11n | fp32 | 30.120 [30.03,31.12] sd 0.41 | 12.990 [12.57,13.62] sd 0.31 | **2.319×** |
| yolo11n | fp16 | 183.140 [182.73,186.06] sd 1.05 | 15.460 [15.10,15.76] sd 0.20 | **11.846×** |
| yolo11s | fp32 | 61.710 [60.58,66.75] sd 2.08 | 27.420 [26.93,30.88] sd 1.43 | **2.251×** |
| yolo11s | fp16 | 350.630 [349.47,354.03] sd 1.26 | 32.890 [32.26,34.07] sd 0.48 | **10.661×** |
| yolo26n | fp32 | 31.320 [31.11,31.98] sd 0.28 | 13.120 [12.97,13.22] sd 0.08 | **2.387×** |
| yolo26n | fp16 | 197.200 [196.58,199.54] sd 0.83 | 16.010 [15.88,16.24] sd 0.11 | **12.317×** |
| yolo26s | fp32 | 64.770 [63.87,72.70] sd 2.88 | 28.240 [28.05,31.22] sd 0.99 | **2.294×** |
| yolo26s | fp16 | 385.590 [384.64,397.69] sd 3.74 | 34.080 [33.75,35.55] sd 0.49 | **11.314×** |
| yolov8n | fp32 | 27.210 [26.97,27.93] sd 0.27 | 11.800 [11.60,12.31] sd 0.23 | **2.306×** |
| yolov8n | fp16 | 155.000 [154.25,156.01] sd 0.52 | 14.290 [13.96,14.60] sd 0.21 | **10.847×** |

完整逐样本数组见 `build-onednn-night/final-bench-1c34cba.json`。

## 正确性与数值证据

1. **ctest**：`ctest --test-dir build-onednn-night -C Release --output-on-failure`，
   1/1 通过。
2. **Python 绑定**：`python -m unittest tests.test_yolocpp -v`，8/8 通过；使用最终
   `yolocpp.dll` 实际以 `backend='onednn'` 运行 `yolo11n.pt`，返回 1 条检测。
3. **fp32 CPU 参考**：5 个模型 `--compare` 全部 exit 0；最差输出最大绝对误差分别为：
   yolo11n `9.251e-05`、yolo11s `1.283e-04`、yolo26n `1.059e-04`、
   yolo26s `3.662e-04`、yolov8n `1.049e-04`。
4. **非 F16C 改动逐层确定性**：每个优化提交后对 yolo11n/yolo11s/yolo26n 的
   fp32/fp16 共 24 个层输出与上一提交逐字节比较（`bitwise_exact=True`）；sink 与
   native-only 中间层另用 `--dump-node` 与关闭 sink/前序二进制逐字节比较通过。
5. **fp16 容差**：依据仓库已有 `docs/precision_torch_cpu_rocm.md` 中 CPU fp16
   0.234%、ROCm fp16 0.697% 的相对 L2 噪声量级，预先采用更保守门限
   `min_cos >= 0.9999`、`rel_l2 <= 0.5%`。最终 5 模型对 CPU fp32 的全层结果：
   min cosine `0.999994024`（yolo26s），max rel-L2 `0.3531%`（yolo26s），全部通过。
6. **F16C 修正依据**：`core.h` 共享 `fp16_to_fp32` 对 half 次正规数存在 2× 缩放误差；
   oneDNN 内部采用精确 IEEE half 反转换，使 fp16 相对 fp32 更接近。F16C 路径与
   精确标量回退路径（强制 `onednn_f16_simd_available()==false` 临时构建）在 3 模型
   ×24 层上逐字节一致。

## 已测量后拒绝的候选

- 删除每节点 `stream_.wait()`：oneDNN CPU stream 为同步 no-op，无收益。
- `convolution_auto`/Winograd：oneDNN x64 源码无 Winograd 实现，auto 不会带来新算法，
  未引入额外改动。
- fp16 Concat/Split 仅写 half 镜像：15 样本中位加速仅 1.002/0.999/1.001×，噪声内，回退。
- 仅对有 native 消费者的 Conv blocked 输出做 fp16 原位舍入：无稳定收益，回退。
- 将并行拷贝阈值从 256 KB 调到 1 MB：fp32 多数回退，回退。
- prepare 阶段预计算 Concat/Split 拷贝计划：仅约 0.5–1% 边缘变化，回退。
- `stream_.wait()`、`std::function` 分派等微小候选未凭假设修改；最终仍有约 82% fp32
  时间在 Conv 上。

## 已知风险与后续建议

- 线程/亲和性 `0x5555` 是本机 CCD0 物理核的最优实测配置，并未硬编码进程序；换机器
  请重新拓扑扫描。`YOLO_CPU_MASK` 由命令行/环境显式选择，默认行为未改。
- 本机 fp16 走到 f32 Conv fallback（量化 weights/activation 保持 fp16 存储语义）。
  Intel CPU 上若 oneDNN f16 Conv primitive 可用，仍走既有独立 f16 Conv 分支；该路径
  未在本机覆盖，也不享受本次 f32 fallback 的 blocked-chain 布局复用，建议在支持的
  Intel CPU 上用 `ONEDNN_VERBOSE=1` 和逐层 golden 再验证。
- 若要继续降低延迟，剩余大头是 Conv 计算和跨局部算子的边界 reorder。下一步值得评估
  的是让 Split/Concat/Add 直接消费 oneDNN blocked 布局，或融合残留 Add/Concat；
  需要更复杂的生命周期/图约束，建议单独分支设计和逐层验证。
- `--dump-node` 对 native-only 输出会在 `get()` 时按需创建 reorder，不影响推理计时，
  但调试下载会多一次转换；这是为保持调试接口正确性有意付出的一次性成本。
- 非 x86 构建沿用仓库现有 CPU ISA 文件约定；本次未在 Linux/非 x86 上构建验证，
  F16C 专用编译单元带运行时 AVX2+F16C+OSXSAVE 门禁，不支持时走完整标量回退。

## 复现命令

```powershell
# 构建最终 Release 产物（build-onednn-night 已被 gitignore）
.\tools\build.ps1 -Backends onednn -BuildDir build-onednn-night -Config Release

# 单模型固定配置
.\build-onednn-night\Release\yolo.exe --model models\yolo11n.pt --backend onednn `
  --threads 8 --cpu-mask 0x00005555 --image build-onednn-night\fixed-input.ppm --bench 5
.\build-onednn-night\Release\yolo.exe --model models\yolo11n.pt --backend onednn `
  --threads 8 --cpu-mask 0x00005555 --image build-onednn-night\fixed-input.ppm --fp16 --bench 5

# 配对比较基线/最终（若 build-onednn-night/baseline-bin 仍在）
.\build-onednn-night\bench_models.ps1 -ExeA build-onednn-night\baseline-bin\yolo.exe `
  -ExeB build-onednn-night\Release\yolo.exe `
  -Models yolo11n,yolo11s,yolo26n,yolo26s,yolov8n -Precisions fp32,fp16 `
  -Samples 11 -Threads 8 -CpuMask 0x00005555
```
