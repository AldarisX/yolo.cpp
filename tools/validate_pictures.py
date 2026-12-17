"""validate_pictures.py - compare all Vulkan models against PyTorch FP32 on a folder.

For each model, the script:
  1. loads every PNG image under the folder, applies the same bilinear letterbox as yolo.cpp;
  2. runs PyTorch FP32 first, records raw detection-head outputs and forward latency;
  3. runs Vulkan FP32/FP16 on every visible Vulkan device (or --device filter), once through
     every image per group;
  4. reports per-model precision and speed, with a five-second cooldown between groups.

The Vulkan timing is backend->run() only. PyTorch timing is the model forward only.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import numpy as np
from PIL import Image

MODELS = ["yolo11n", "yolo11s", "yolov8n", "yolov8s", "yolo26n", "yolo26s"]


def letterbox(path: str, size: int = 640) -> np.ndarray:
    """Match src/image.cpp: bilinear resize, RGB [0,1], NCHW, pad 114/255."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    iw = min(size, int(math.floor(w * scale + 0.5)))
    ih = min(size, int(math.floor(h * scale + 0.5)))
    px = (size - iw) // 2
    py = (size - ih) // 2
    out = np.full((3, size, size), 114.0 / 255.0, dtype=np.float32)
    if iw == w and ih == h:
        out[:, py:py + ih, px:px + iw] = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        return out
    sx = w / iw
    sy = h / ih
    yy = np.maximum(0.0, (np.arange(ih, dtype=np.float32) + 0.5) * sy - 0.5)
    y0 = yy.astype(np.int32)
    y1 = np.minimum(h - 1, y0 + 1)
    wy = (yy - y0)[:, None, None]
    xx = np.maximum(0.0, (np.arange(iw, dtype=np.float32) + 0.5) * sx - 0.5)
    x0 = xx.astype(np.int32)
    x1 = np.minimum(w - 1, x0 + 1)
    wx = (xx - x0)[None, :, None]
    p00 = rgb[y0[:, None], x0[None, :], :].astype(np.float32)
    p01 = rgb[y0[:, None], x1[None, :], :].astype(np.float32)
    p10 = rgb[y1[:, None], x0[None, :], :].astype(np.float32)
    p11 = rgb[y1[:, None], x1[None, :], :].astype(np.float32)
    top = p00 * (1.0 - wx) + p01 * wx
    bot = p10 * (1.0 - wx) + p11 * wx
    val = (top * (1.0 - wy) + bot * wy) / 255.0
    out[:, py:py + ih, px:px + iw] = val.transpose(2, 0, 1)
    return out



def raw_heads_from_engine(
    model_path: str, image_paths: list[str], device: int, fp16: bool, reps: int, warmup: int
):
    import yolocpp

    eng = yolocpp.YOLO(model_path, backend="vulkan", device=device, fp16=fp16, threads=32)
    arrays = []
    times = []
    # One group warmup, then all images back-to-back. bench(..., warmup=0) keeps the
    # actual timed path to backend->run() plus the already-required input setup.
    eng.bench(image_paths[0], reps=1, warmup=warmup)
    for path in image_paths:
        eng.predict(path, conf=0.0, iou=0.45, max_det=300, keep_img=False)
        arrays.append(eng.raw_outputs())
        times.append(eng.bench(path, reps=reps, warmup=0))
    eng.__del__()
    return arrays, times


def compare(a: list[np.ndarray], b: list[np.ndarray]):
    rows = []
    for x, y in zip(a, b):
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        if x.size != y.size:
            raise RuntimeError(f"output size mismatch: {x.size} vs {y.size}")
        n1, n2 = float(x @ x), float(y @ y)
        cos = float(x @ y / np.sqrt(n1 * n2)) if n1 and n2 else 0.0
        d = x - y
        rows.append((cos, float(np.sqrt(np.mean(d * d))), float(np.max(np.abs(d)))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pictures", default=r"C:\Users\admin\Pictures")
    ap.add_argument("--out", default="build/validation_pictures.json")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--device", default="all", help="all, RTX, AMD")
    ap.add_argument("--cooldown", type=float, default=5.0)
    ap.add_argument("--reps", type=int, default=1,
                    help="timed backend runs per image; use >1 to keep a dGPU boosted")
    ap.add_argument("--warmup", type=int, default=3,
                    help="group warmup runs before the first image")
    ap.add_argument("--torch-device", default="cuda")
    ap.add_argument("--limit", type=int, default=0, help="debug only: first N images")
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO
    import yolocpp

    root = Path(args.pictures)
    images = sorted(str(p) for p in root.rglob("*.png"))
    if not images:
        raise SystemExit("no PNG images found")
    if args.limit > 0:
        images = images[:args.limit]
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    devices = yolocpp.list_devices()
    wanted = [d for d in devices if args.device == "all" or args.device.lower() in d.name.lower()]
    if not wanted:
        raise SystemExit(f"no Vulkan device matches {args.device}: {devices}")
    torch_device = torch.device(args.torch_device if torch.cuda.is_available() else "cpu")
    torch_name = torch.cuda.get_device_name(torch_device) if torch.cuda.is_available() else str(torch_device)
    report = {"images": images, "models": {}, "pytorch_device": f"{torch_device} ({torch_name})",
              "vulkan_reps": args.reps, "vulkan_warmup": args.warmup}

    first_group = True
    for model_name in models:
        model_path = str(Path("models") / f"{model_name}.pt")
        if not Path(model_path).is_file():
            raise SystemExit(f"missing model: {model_path}")
        print(f"\n=== {model_name}: PyTorch FP32 reference ===", flush=True)
        if not first_group:
            time.sleep(args.cooldown)
        first_group = False
        yolo = YOLO(model_path)
        net = yolo.model.float().eval().to(torch_device)
        inputs = [letterbox(p) for p in images]

        # Warm up and record the reference forward once per image.
        with torch.inference_mode():
            warm = torch.from_numpy(inputs[0][None]).to(torch_device)
            for _ in range(3):
                net(warm)
            if torch.cuda.is_available():
                torch.cuda.synchronize(torch_device)
        ref_heads = []
        ref_times = []
        for x in inputs:
            t = torch.from_numpy(x[None]).to(torch_device)
            start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            end = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None
            if start is not None:
                torch.cuda.synchronize(torch_device)
                start.record()
            with torch.inference_mode():
                out = net(t)
            if end is not None:
                end.record()
                torch.cuda.synchronize(torch_device)
                ref_times.append(float(start.elapsed_time(end)))
            else:
                ref_times.append(0.0)
            node = out[1]
            if isinstance(node, dict) and "one2many" in node:
                node = node["one2many"]
            boxes = node["boxes"]
            scores = node["scores"]
            heads = []
            off = 0
            for feat in node["feats"]:
                shape = tuple(int(v) for v in feat.shape)
                n = shape[-2] * shape[-1]
                b = boxes[:, :, off:off + n]
                c = scores[:, :, off:off + n]
                packed = torch.cat([b, c], dim=1)
                heads.append(packed.detach().float().cpu().numpy().reshape(1, packed.shape[1], shape[-2], shape[-1]).copy())
                off += n
            ref_heads.append(heads)
        del net, yolo

        rec = {"models": model_name, "pytorch": {"times_ms": ref_times, "mean_ms": float(np.mean(ref_times))}}
        for dev in wanted:
            for fp16 in (False, True):
                group = f"{dev.name}/{ 'fp16' if fp16 else 'fp32'}"
                print(f"=== {model_name}: {group} ===", flush=True)
                time.sleep(args.cooldown)
                engine_heads, engine_times = raw_heads_from_engine(
                    model_path, images, dev.index, fp16, args.reps, args.warmup)
                per_image = []
                for i, (ref, got) in enumerate(zip(ref_heads, engine_heads)):
                    rows = compare(got, ref)
                    per_image.append({"image": images[i], "outputs": rows})
                all_rows = [r for im in per_image for r in im["outputs"]]
                rec[group] = {
                    "times_ms": engine_times,
                    "mean_ms": float(np.mean(engine_times)),
                    "min_cos": float(min(r[0] for r in all_rows)),
                    "mean_cos": float(np.mean([r[0] for r in all_rows])),
                    "max_rms": float(max(r[1] for r in all_rows)),
                    "max_abs_diff": float(max(r[2] for r in all_rows)),
                    "images": per_image,
                }
                print(f"  speed {np.mean(engine_times):.3f} ms  min_cos {rec[group]['min_cos']:.9f}", flush=True)
        report["models"][model_name] = rec

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
