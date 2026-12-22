# Vulkan Attention Reshape 零拷贝

日期：2026-12-13

> 备注：本文的性能数据是当次构建下的开/关对比。跨版本、跨设备的绝对耗时以 README 的 Vulkan 参考表为准。

## 问题

YOLO11 / YOLO26 的 C2PSA attention 中存在形状变化但元素数不变的 `Reshape`。旧 Vulkan lowering 把它实现成 `vkCmdCopyBuffer`，会额外产生：

- 1 个 copy command；
- 1 个依赖点；
- 整张中间特征图的写回与读取。

`Reshape` 本身只是连续 NCHW buffer 的维度重解释，不需要搬运数据。

## 实现

`src/backend_vulkan.cpp` 新增安全的 Reshape view 分析：

- 输出不能是 graph output 或 layer output；
- 元素数必须保持不变；
- 输出消费者限定为 MatMul、Transpose、Conv、Add、Split；
- view 可以叠加在已有 Split view 上；
- Depthwise Conv 增加输入 view offset 支持（`P_XOFF`）。

可通过 `YOLO_VK_RESHAPE_ALIAS=0` 回退旧的 copy 路径。

## 命令数变化

RTX 5070、yolo11n FP16：

| 配置 | 命令 | copy | barrier |
|---|---:|---:|---:|
| copy | 102 | 6 | 75 |
| view | 99 | 3 | 73 |

RTX 5070、yolo26n FP16：

| 配置 | 命令 | copy | barrier |
|---|---:|---:|---:|
| copy | 129 | 12 | 96 |
| view | 123 | 6 | 92 |

## 正确性

RTX 5070 与 AMD 610M 上，对 yolo11n / yolo26n 分别运行 view 开/关，并 dump 全部 24 个 layer output。四种设备/模型组合的 96 个文件按 SHA-256 配对比较，全部一致。

过程中还修复了一个 view 偏移组合问题：Split copy 的 `src_base` / `dst_base` 现在会与已有 view offset 相加，而不是被覆盖。该问题只有在 Reshape view 继续流入 Split 时才会出现，逐层字节对比已覆盖该路径。

## 性能

测量为 `backend->run()`，开启 SPPF 融合，交错开/关取中位数：

| 设备 | 模型 | copy | view |
|---|---|---:|---:|
| AMD 610M FP16 | yolo11n | 21.67 ms | 21.63 ms |
| AMD 610M FP16 | yolo26n | 22.33 ms | 22.26 ms |
| RTX 5070 FP16 | yolo11n | 3.77 ms | 3.81 ms |
| RTX 5070 FP16 | yolo26n | 4.02 ms | 3.98 ms |

核显上的收益更稳定；独显受显示核显供帧和功耗状态影响，整帧波动约 ±0.04 ms，但命令、拷贝和 barrier 数量确定下降。
