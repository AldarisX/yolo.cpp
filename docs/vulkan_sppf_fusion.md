# Vulkan SPPF MaxPool 链融合

日期：2026-12-13

> 备注：本文的性能数据是当次构建下的开/关对比。跨版本、跨设备的绝对耗时以 README 的 Vulkan 参考表为准。

## 改动

YOLOv8 / YOLO11 的 SPPF 会把同一个输入依次送入三个 `5x5, stride=1, pad=2` MaxPool，并把输入与三个池化结果做通道 Concat。原实现是 3 个 dispatch、2 个中间全局读写和 2 个跨 kernel 依赖点。

新增 `src/shaders/maxpool_chain.comp`：

- 每个 channel plane 由一个 workgroup 处理；
- 输入与中间结果在两块 shared-memory plane 间 ping-pong；
- 一次 dispatch 写出全部 MaxPool 结果；
- 只融合形状相同、stride=1、`pad == kernel/2` 的奇数核连续 MaxPool；
- plane 上限 1024 元素，避免超额占用 shared memory。

设备调度：

| 设备类型 | workgroup |
|---|---:|
| 核显（当前 AMD 610M，Wave64） | 128 |
| 独显（当前 RTX 5070，subgroup 32） | 256 |

两者都是设备 subgroup 大小的整数倍。`VK_EXT_subgroup_size_control` 仍只用于标准 Khronos 的 subgroup 配置；没有引入厂商专用计算扩展。

## 正确性

对 RTX 5070 与 AMD 610M，分别运行融合开/关，并 dump `9.SPPF.mp0`、`9.SPPF.mp1`、`9.SPPF.mp2`。6 组输出文件的 SHA-256 均逐字节一致。示例：

```text
RTX mp2 fused/off:  226ECAA3F6B8B7B25033554B7218D9945F50088901754B98C04D17215769C5E7
AMD mp2 fused/off:  7594BF811D8C8973B050245879731D9AD271DACFC80953FD1DF8C68399E35C98
```

逐字节一致意味着融合没有改变 fp16/fp32 的存储或舍入语义。

## 性能

测量为 `backend->run()`，单张 640x640，交替开/关并取 3 次中位数。

| 设备 | 模型 | 融合关 | 融合开 |
|---|---|---:|---:|
| RTX 5070 fp16 | yolo11n | 2.59 ms | 2.59 ms |
| RTX 5070 fp16 | yolo26n | 2.79 ms | 2.77 ms |
| RTX 5070 fp16 | yolov8n | 2.55 ms | 2.56 ms |
| 610M fp16 | yolo11n | 21.80 ms | 21.77 ms |
| 610M fp16 | yolo26n | 22.48 ms | 22.50 ms |
| 610M fp16 | yolov8n | 26.76 ms | 26.70 ms |

整帧耗时基本持平，因为 SPPF 的池化原本可以和相邻工作重叠。收益主要体现在 GPU 工作量：

- RTX 5070 上 SPPF MaxPool 节点总时间约从 `0.142 ms` 降到 `0.015 ms`；
- 每帧少 2 个 dispatch、2 个跨 kernel 依赖点和 2 次中间全局读写；
- 核显同时承担桌面输出时，这部分工作量和同步压力下降更符合“减轻图形压力”的目标。

## 依据

- Khronos Vulkan Guide, Compute Shaders：workgroup、shared memory 和 local barrier 的适用范围。
  https://docs.vulkan.org/guide/latest/compute_shaders.html
- Khronos Vulkan Guide, Subgroups：workgroup 大小与 subgroup 大小的关系。
  https://docs.vulkan.org/guide/latest/subgroups.html
- NVIDIA Vulkan Dos and Don'ts：减少 barrier、避免大量小 dispatch、复用静态命令。
  https://developer.nvidia.com/blog/vulkan-dos-donts/
- AMD RDNA Performance Guide：批量 barrier、少 submission、静态内存分配。
  https://gpuopen.com/learn/rdna-performance-guide/
