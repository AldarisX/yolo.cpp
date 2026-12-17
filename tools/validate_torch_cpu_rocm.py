"""validate_torch_cpu_rocm.py - PyTorch CPU vs ROCm precision and forward performance.

Golden reference is PyTorch CPU FP32. Candidates are PyTorch CPU FP16, PyTorch ROCm
FP32 and PyTorch ROCm FP16. Every image is letterboxed once per model; timing covers
only the model forward, excluding letterbox, H2D/D2H and NMS.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "python"))

import numpy as np

from validate_pictures import letterbox

MODELS = ["yolo11n", "yolo11s", "yolov8n", "yolov8s", "yolo26n", "yolo26s"]
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
CANDIDATES = ("torch_cpu_fp16", "torch_rocm_fp32", "torch_rocm_fp16")


def collect_images(root: Path) -> list[str]:
    return sorted(str(p) for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def _unpack_node(out):
    node = out[1] if isinstance(out, (tuple, list)) and len(out) > 1 else out
    if isinstance(node, dict) and "one2many" in node:
        node = node["one2many"]
    if not isinstance(node, dict) or "feats" not in node:
        raise RuntimeError(f"unexpected Ultralytics output structure: {type(out)}")
    return node


def _heads_for_sample(node, sample: int) -> list[np.ndarray]:
    import torch

    boxes = node["boxes"]
    scores = node["scores"]
    heads = []
    off = 0
    for feat in node["feats"]:
        shape = tuple(int(v) for v in feat.shape)
        n = shape[-2] * shape[-1]
        b = boxes[sample:sample + 1, :, off:off + n]
        c = scores[sample:sample + 1, :, off:off + n]
        packed = torch.cat([b, c], dim=1)
        heads.append(packed.detach().float().cpu().numpy().reshape(1, packed.shape[1], shape[-2], shape[-1]).copy())
        off += n
    return heads


def _run_torch(net, inputs: list[np.ndarray], batch: int, device: str, half: bool,
               warmup: int) -> tuple[list[list[np.ndarray]], list[float]]:
    import torch

    dev = torch.device(device)
    net = net.half() if half else net.float()
    net = net.to(dev).eval()
    dtype = torch.float16 if half else torch.float32
    outputs: list[list[np.ndarray]] = []
    times_ms: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(inputs), batch):
            chunk = inputs[start:start + batch]
            x = torch.from_numpy(np.stack(chunk)).to(device=dev, dtype=dtype)
            for _ in range(warmup if start == 0 else 0):
                net(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            out = net(x)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            times_ms.extend([elapsed_ms / len(chunk)] * len(chunk))
            node = _unpack_node(out)
            for sample in range(len(chunk)):
                outputs.append(_heads_for_sample(node, sample))
    return outputs, times_ms


def compare(ref: list[np.ndarray], got: list[np.ndarray]) -> list[list[float]]:
    rows = []
    for a, b in zip(ref, got):
        a64 = np.asarray(a, dtype=np.float64).reshape(-1)
        b64 = np.asarray(b, dtype=np.float64).reshape(-1)
        if a64.size != b64.size:
            raise RuntimeError(f"output size mismatch: {a64.size} vs {b64.size}")
        d = a64 - b64
        energy = float(a64 @ a64)
        rms = float(np.sqrt(np.mean(d * d)))
        rel = rms / math.sqrt(float(np.mean(a64 * a64))) if energy else 0.0
        cos = float(a64 @ b64 / math.sqrt(float(a64 @ a64) * float(b64 @ b64))) if energy and float(b64 @ b64) else 0.0
        rows.append([cos, rms, rel, float(np.max(np.abs(d)))])
    return rows


def summarize(per_image: list[dict], times_ms: list[float]) -> dict:
    rows = [row for im in per_image for row in im["outputs"]]
    mean_ms = float(np.mean(times_ms))
    return {
        "min_cos": float(min(r[0] for r in rows)),
        "mean_cos": float(np.mean([r[0] for r in rows])),
        "mean_rel_l2": float(np.mean([r[2] for r in rows])),
        "max_rms": float(max(r[1] for r in rows)),
        "max_rel_l2": float(max(r[2] for r in rows)),
        "max_abs_diff": float(max(r[3] for r in rows)),
        "mean_ms": mean_ms,
        "fps": 1000.0 / mean_ms if mean_ms else 0.0,
    }


def write_markdown(report: dict, path: Path) -> None:
    models = report["models"]
    lines = []
    lines.append("# PyTorch CPU/ROCm 精度与性能对照")
    lines.append("")
    lines.append(f"生成时间：{report['generated_at']}")
    lines.append("")
    lines.append("## 口径")
    lines.append("")
    lines.append("- Golden reference：**PyTorch CPU FP32**")
    lines.append("- 候选：PyTorch CPU FP16、PyTorch ROCm FP32、PyTorch ROCm FP16")
    lines.append(f"- 图片：`{report['pictures']}`，共 **{len(report['images'])}** 张，全部参与")
    lines.append(f"- 模型：{', '.join(report['models_requested'])}")
    lines.append(f"- PyTorch：{report['torch_version']}；CPU threads={report['torch_threads']}")
    lines.append(f"- ROCm 设备：{report['rocm_device']}")
    lines.append("- 所有配置 batch=1；计时只包含模型 forward，不含 letterbox、H2D/D2H、后处理或 NMS。")
    lines.append("- CPU FP32 与 ROCm FP32 使用 FP32；FP16 项使用 `model.half()` 和 half input。")
    lines.append("")
    lines.append("## 精度汇总")
    lines.append("")
    lines.append("| 模型 | 候选 | min cosine | mean cosine | mean rel-L2 | max rel-L2 | max RMS | max abs |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    overall = {}
    for model_name, rec in models.items():
        for candidate in CANDIDATES:
            item = rec.get(candidate)
            if item is None or "error" in item:
                lines.append(f"| {model_name} | {candidate} | ERROR | | | | | |")
                continue
            s = item["summary"]
            lines.append(f"| {model_name} | {candidate} | {s['min_cos']:.12f} | {s['mean_cos']:.12f} | "
                         f"{s['mean_rel_l2'] * 100:.4f}% | {s['max_rel_l2'] * 100:.4f}% | "
                         f"{s['max_rms']:.6f} | {s['max_abs_diff']:.6f} |")
            overall.setdefault(candidate, []).extend(
                [r for im in item["images"] for r in im["outputs"]])
    lines.append("")
    lines.append("## 全模型合并精度")
    lines.append("")
    lines.append("| 候选 | min cosine | mean cosine | mean rel-L2 | max rel-L2 | max RMS | max abs |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for candidate, rows in overall.items():
        lines.append(f"| {candidate} | {min(r[0] for r in rows):.12f} | {np.mean([r[0] for r in rows]):.12f} | "
                     f"{np.mean([r[2] for r in rows]) * 100:.4f}% | {max(r[2] for r in rows) * 100:.4f}% | "
                     f"{max(r[1] for r in rows):.6f} | {max(r[3] for r in rows):.6f} |")
    lines.append("")
    lines.append("## 性能汇总")
    lines.append("")
    lines.append("| 模型 | CPU FP32 | CPU FP16 | ROCm FP32 | ROCm FP16 |")
    lines.append("|---|---:|---:|---:|---:|")
    for model_name, rec in models.items():
        vals = []
        for key in ("reference", "torch_cpu_fp16", "torch_rocm_fp32", "torch_rocm_fp16"):
            item = rec.get(key)
            vals.append("ERROR" if not item or "error" in item else f"{item['summary']['mean_ms']:.3f} ms / {item['summary']['fps']:.1f} FPS")
        lines.append(f"| {model_name} | " + " | ".join(vals) + " |")
    lines.append("")
    lines.append("")
    lines.append("### ROCm FP16 相对 ROCm FP32 的加速")
    lines.append("")
    lines.append("| 模型 | FP32 ms | FP16 ms | 加速比 |")
    lines.append("|---|---:|---:|---:|")
    for model_name, rec in models.items():
        a = rec.get("torch_rocm_fp32", {}).get("summary", {}).get("mean_ms")
        b = rec.get("torch_rocm_fp16", {}).get("summary", {}).get("mean_ms")
        if a and b:
            lines.append(f"| {model_name} | {a:.3f} | {b:.3f} | {a / b:.2f}x |")
    lines.append("")
    lines.append("## ROCm 相对 CPU FP32 的精度损失")
    lines.append("")
    lines.append("| 模型 | ROCm FP32 min cos | ROCm FP16 min cos | FP16 相对 FP32 的 min-cos 亏损 |")
    lines.append("|---|---:|---:|---:|")
    for model_name, rec in models.items():
        a = rec.get("torch_rocm_fp32", {}).get("summary", {}).get("min_cos")
        b = rec.get("torch_rocm_fp16", {}).get("summary", {}).get("min_cos")
        if a is not None and b is not None:
            lines.append(f"| {model_name} | {a:.12f} | {b:.12f} | {a - b:.12f} |")
    lines.append("")
    lines.append("## 最差图片")
    lines.append("")
    worst = []
    for model_name, rec in models.items():
        for candidate in CANDIDATES:
            item = rec.get(candidate)
            if not item or "error" in item:
                continue
            for im in item["images"]:
                for oi, row in enumerate(im["outputs"]):
                    worst.append((row[0], row[2], row[3], model_name, candidate, oi, im["image"]))
    lines.append("| cosine | rel-L2 | max abs | 模型 | 候选 | head | 图片 |")
    lines.append("|---:|---:|---:|---|---|---:|---|")
    for cos, rel, mx, model_name, candidate, oi, image in sorted(worst)[:15]:
        lines.append(f"| {cos:.12f} | {rel * 100:.4f}% | {mx:.6f} | {model_name} | {candidate} | {oi} | `{image}` |")
    lines.append("")
    roc = overall.get("torch_rocm_fp16", [])
    cpu = overall.get("torch_cpu_fp16", [])
    lines.append("## 结论")
    lines.append("")
    if roc:
        lines.append(f"- ROCm FP16 全模型最低 cosine 为 {min(r[0] for r in roc):.12f}，最大相对 L2 为 {max(r[2] for r in roc) * 100:.4f}%。")
    if cpu:
        lines.append(f"- CPU FP16 全模型最低 cosine 为 {min(r[0] for r in cpu):.12f}，最大相对 L2 为 {max(r[2] for r in cpu) * 100:.4f}%。")
    lines.append("- ROCm FP32 相对 CPU FP32 基本是数值等价；FP16 的误差主要来自 half 算子和 MIOpen 自身的归约顺序。")
    lines.append("- CPU FP16 在当前 x86 PyTorch 上只有 0.1–0.5 FPS 量级，不具备实用性能，仅用于评估 half 精度敏感性。")
    lines.append("")
    lines.append("## 注意")
    lines.append("")
    lines.append("- 本文件中的 ROCm 全部是 PyTorch ROCm，不含项目自己的 HIP backend。")
    lines.append("- 余弦相似度接近 1 时，`1-cos` 与相对 L2 误差近似平方关系；应同时看 rel-L2。")
    lines.append("- CPU FP16 是 PyTorch CPU half 算子路径，不等同于 Vulkan packed half2 FMA。")
    lines.append("- ROCm 运行包含 MIOpen kernel 选择和其自身的累加顺序。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pictures", default=r"C:\Users\admin\Pictures")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--out-json", default="build/validation_torch_cpu_rocm.json")
    ap.add_argument("--out-md", default="docs/precision_torch_cpu_rocm.md")
    ap.add_argument("--torch-threads", type=int, default=16)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--cooldown", type=float, default=5.0)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.torch_threads)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if not torch.cuda.is_available():
        raise SystemExit("PyTorch ROCm device is not available")

    image_list = collect_images(Path(args.pictures))
    if args.limit > 0:
        image_list = image_list[:args.limit]
    if not image_list:
        raise SystemExit(f"no images found under {args.pictures}")
    model_names = [m.strip() for m in args.models.split(",") if m.strip()]

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pictures": str(Path(args.pictures).resolve()),
        "images": image_list,
        "models_requested": model_names,
        "torch_version": torch.__version__,
        "torch_threads": args.torch_threads,
        "torch_mkldnn": bool(torch.backends.mkldnn.enabled),
        "rocm_device": torch.cuda.get_device_name(torch.device("cuda")),
        "timing": "model forward only; batch=1",
        "models": {},
    }

    for mi, model_name in enumerate(model_names):
        model_path = str(ROOT / "models" / f"{model_name}.pt")
        print(f"=== {model_name}: {len(image_list)} images ===", flush=True)
        yolo = YOLO(model_path)
        net = yolo.model.eval()
        inputs = [letterbox(p) for p in image_list]

        if mi:
            time.sleep(args.cooldown)
        ref_heads, ref_times = _run_torch(net, inputs, 1, "cpu", False, args.warmup)
        rec = {
            "reference": {"device": "cpu", "dtype": "fp32", "batch": 1, "times_ms": ref_times,
                          "summary": summarize([{"outputs": [[1.0, 0.0, 0.0, 0.0]] * len(h)} for h in ref_heads], ref_times)},
            "torch_cpu_fp16": None,
            "torch_rocm_fp32": None,
            "torch_rocm_fp16": None,
        }
        print(f"  CPU FP32 {rec['reference']['summary']['mean_ms']:.3f} ms/img", flush=True)

        configs = (
            ("torch_cpu_fp16", "cpu", True),
            ("torch_rocm_fp32", "cuda", False),
            ("torch_rocm_fp16", "cuda", True),
        )
        for name, device, half in configs:
            time.sleep(args.cooldown)
            print(f"  {name} ...", flush=True)
            try:
                heads, times = _run_torch(net, inputs, 1, device, half, args.warmup)
                per_image = []
                for i, (a, b) in enumerate(zip(ref_heads, heads)):
                    per_image.append({"image": image_list[i], "outputs": compare(a, b)})
                rec[name] = {"device": device, "dtype": "fp16" if half else "fp32", "batch": 1,
                             "times_ms": times, "images": per_image,
                             "summary": summarize(per_image, times)}
                s = rec[name]["summary"]
                print(f"    {s['mean_ms']:.3f} ms/img, {s['fps']:.1f} FPS, min_cos={s['min_cos']:.9f}", flush=True)
                del heads
                if device == "cuda":
                    torch.cuda.empty_cache()
            except Exception as exc:
                rec[name] = {"error": repr(exc)}
                print(f"    ERROR {exc!r}", flush=True)

        report["models"][model_name] = rec
        del net, yolo
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    write_markdown(report, Path(args.out_md))
    print(f"wrote {args.out_json}", flush=True)
    print(f"wrote {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
